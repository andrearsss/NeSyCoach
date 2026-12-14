package it.unitesi.coachingkg.mobile

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile

class DocumentTreeCsvWriter(
    private val context: Context
) {
    fun write(directory: DocumentFile, inputFilename: String, suffix: String, content: String): Uri {
        val base = inputFilename.substringBeforeLast('.')
        val outputName = "$base$suffix"
        directory.findFile(outputName)?.delete()
        val outputFile = directory.createFile("text/csv", outputName)
            ?: error("Failed to create output file $outputName")

        context.contentResolver.openOutputStream(outputFile.uri)?.bufferedWriter(Charsets.UTF_8)?.use { writer ->
            writer.write(content)
        } ?: error("Failed to open output stream for $outputName")

        return outputFile.uri
    }
}
