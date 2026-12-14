package it.unitesi.coachingkg.mobile

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile

class DocumentTreeSrtWriter(
    private val context: Context
) {
    fun write(directory: DocumentFile, inputFilename: String, content: String): Uri {
        val outputName = inputFilename.substringBeforeLast('.') + ".srt"
        directory.findFile(outputName)?.delete()
        val outputFile = directory.createFile("application/x-subrip", outputName)
            ?: error("Failed to create output file $outputName")

        context.contentResolver.openOutputStream(outputFile.uri)?.bufferedWriter(Charsets.UTF_8)?.use { writer ->
            writer.write(content)
        } ?: error("Failed to open output stream for $outputName")

        return outputFile.uri
    }
}
