package it.unitesi.coachingkg.mobile

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.isVisible
import androidx.documentfile.provider.DocumentFile
import androidx.lifecycle.lifecycleScope
import it.unitesi.coachingkg.core.model.BatchJobResult
import it.unitesi.coachingkg.core.model.BatchJobSpec
import it.unitesi.coachingkg.mobile.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var batchProcessor: MobileBatchProcessor

    private val selectedVideos = mutableListOf<Uri>()
    private var inputFolderUri: Uri? = null
    private var outputDirectoryUri: Uri? = null
    private val timeFormatter = SimpleDateFormat("HH:mm:ss", Locale.ROOT)

    private val selectVideosLauncher = registerForActivityResult(
        ActivityResultContracts.OpenMultipleDocuments()
    ) { uris ->
        selectedVideos.clear()
        selectedVideos += uris
        uris.forEach { contentResolver.takePersistableUriPermission(it, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        binding.selectedVideosText.text = if (uris.isEmpty()) {
            getString(R.string.no_videos_selected)
        } else {
            "Selected videos (${uris.size}):\n" + uris.joinToString("\n") { it.toString() }
        }
    }

    private val selectInputFolderLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { uri ->
        if (uri != null) {
            inputFolderUri = uri
            contentResolver.takePersistableUriPermission(
                uri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
            binding.inputFolderText.text = "Input folder:\n$uri"
        }
    }

    private val selectOutputLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { uri ->
        if (uri != null) {
            outputDirectoryUri = uri
            contentResolver.takePersistableUriPermission(
                uri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
            )
            binding.outputDirectoryText.text = "Output directory:\n$uri"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        batchProcessor = MobileBatchProcessor(applicationContext)

        binding.selectVideosButton.setOnClickListener {
            selectVideosLauncher.launch(arrayOf("video/*"))
        }

        binding.selectInputFolderButton.setOnClickListener {
            selectInputFolderLauncher.launch(null)
        }

        binding.selectOutputButton.setOnClickListener {
            selectOutputLauncher.launch(null)
        }

        binding.runBatchButton.setOnClickListener {
            runBatch()
        }

        binding.repetitionsInput.isEnabled = binding.profilingCheckbox.isChecked
        binding.profilingCheckbox.setOnCheckedChangeListener { _, isChecked ->
            binding.repetitionsInput.isEnabled = isChecked
        }
    }

    override fun onDestroy() {
        batchProcessor.shutdown()
        super.onDestroy()
    }

    private fun runBatch() {
        val outputUri = outputDirectoryUri
        if (outputUri == null || DocumentFile.fromTreeUri(this, outputUri) == null) {
            Toast.makeText(this, "Select an output folder.", Toast.LENGTH_SHORT).show()
            return
        }

        val inputUris: List<Uri>
        if (inputFolderUri != null) {
            inputUris = collectVideosFromInputFolder(inputFolderUri!!)
            if (inputUris.isEmpty()) {
                Toast.makeText(this, "No MP4 files found in exercise subfolders.", Toast.LENGTH_SHORT).show()
                return
            }
            appendLog("Collected ${inputUris.size} video(s) from input folder.")
        } else if (selectedVideos.isNotEmpty()) {
            inputUris = selectedVideos.toList()
        } else {
            Toast.makeText(this, "Select an input folder or individual videos.", Toast.LENGTH_SHORT).show()
            return
        }

        val modelVariant = when (binding.modelVariantGroup.checkedRadioButtonId) {
            R.id.modelLite -> "lite"
            R.id.modelFull -> "full"
            else -> "heavy"
        }

        val spec = BatchJobSpec(
            inputUris = inputUris.map(Uri::toString),
            outputDirectoryUri = outputUri.toString(),
            inferExerciseFromFilename = true,
            debugCsv = binding.debugCsvCheckbox.isChecked,
            profiling = binding.profilingCheckbox.isChecked,
            modelVariant = modelVariant
        )

        val reps = binding.repetitionsInput.text?.toString()?.toIntOrNull()?.coerceAtLeast(1) ?: 1

        binding.progressBar.isVisible = true
        binding.progressBar.max = inputUris.size
        binding.progressBar.progress = 0
        binding.runBatchButton.isEnabled = false
        appendLog("Starting batch inference on ${inputUris.size} video(s) [model: $modelVariant]...")

        lifecycleScope.launch {
            val startedAtMs = System.currentTimeMillis()
            appendLog("Starting at ${timeFormatter.format(Date(startedAtMs))}")
            try {
                var lastResults: List<BatchJobResult> = emptyList()
                val startIndex = if (spec.profiling) batchProcessor.nextProfilingStartIndex(spec) else 1
                val runReps = if (spec.profiling) reps else 1
                for (offset in 0 until runReps) {
                    val rep = startIndex + offset
                    if (spec.profiling) appendLog("=== Profiling repetition: folder $modelVariant$rep (${offset + 1}/$runReps this run) ===")
                    lastResults = batchProcessor.process(
                        spec,
                        profilingRun = if (spec.profiling) rep else null
                    ) { progress, total, message ->
                        withContext(Dispatchers.Main) {
                            binding.progressBar.max = total
                            binding.progressBar.progress = progress
                            appendLog(message)
                        }
                    }
                    if (offset < runReps - 1) System.gc()
                }
                binding.progressBar.isVisible = false
                val successCount = lastResults.count { it.success }
                appendLog("Batch completed. $successCount/${lastResults.size} videos processed successfully.")
                val finishedAtMs = System.currentTimeMillis()
                val durationMinutes = (finishedAtMs - startedAtMs) / 60000.0
                appendLog("Finished at ${timeFormatter.format(Date(finishedAtMs))} - total duration: ${String.format(Locale.ROOT, "%.1f", durationMinutes)} minutes")
            } finally {
                binding.runBatchButton.isEnabled = true
            }
        }
    }

    private fun collectVideosFromInputFolder(folderUri: Uri): List<Uri> {
        val root = DocumentFile.fromTreeUri(this, folderUri) ?: return emptyList()
        val exerciseFolders = listOf("squat", "ttouchers", "gmornings", "bsquat", "hknees", "sgators", "ajrope")
        return exerciseFolders.flatMap { exercise ->
            val subdir = root.findFile(exercise) ?: return@flatMap emptyList()
            subdir.listFiles()
                .filter { it.isFile && it.name?.endsWith(".mp4", ignoreCase = true) == true }
                .map { it.uri }
        }
    }

    private fun appendLog(message: String) {
        val current = binding.logText.text?.toString().orEmpty()
        binding.logText.text = buildString {
            append(current)
            if (current.isNotEmpty()) {
                append("\n")
            }
            append(message)
        }
        binding.logScrollView.post { binding.logScrollView.fullScroll(View.FOCUS_DOWN) }
    }
}
