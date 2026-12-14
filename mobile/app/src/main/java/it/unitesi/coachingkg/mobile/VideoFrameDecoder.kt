package it.unitesi.coachingkg.mobile

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.Image
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.util.Log
import kotlinx.coroutines.yield

private const val DTAG = "VideoDecoder"
private const val TIMEOUT_US = 10_000L

class VideoFrameDecoder(
    private val context: Context
) : AutoCloseable {

    // Reused across frames to avoid per-frame ~4–8 MB heap allocation.
    private var argbBuffer = IntArray(0)

    suspend fun decode(
        uri: Uri,
        onFrame: suspend (bitmap: Bitmap, frameIndex: Int, fps: Double, captureNs: Long) -> Unit
    ) {
        val fps = retrieveFps(uri)
        Log.d(DTAG, "fps=$fps uri=$uri")

        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(context, uri, null)

            val trackIndex = (0 until extractor.trackCount).firstOrNull { i ->
                extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME)
                    ?.startsWith("video/") == true
            } ?: run {
                Log.w(DTAG, "no video track found")
                return
            }

            extractor.selectTrack(trackIndex)
            val format = extractor.getTrackFormat(trackIndex)
            val mime = format.getString(MediaFormat.KEY_MIME)!!

            val rotation = if (format.containsKey(MediaFormat.KEY_ROTATION))
                format.getInteger(MediaFormat.KEY_ROTATION) else 0
            Log.d(DTAG, "video rotation=$rotation")

            val codec = MediaCodec.createDecoderByType(mime)
            try {
                // ByteBuffer output mode (null surface) enables getOutputImage()
                codec.configure(format, null, null, 0)
                codec.start()
                decodeLoop(codec, extractor, fps, rotation, onFrame)
            } finally {
                codec.stop()
                codec.release()
            }
        } finally {
            extractor.release()
        }
    }

    private suspend fun decodeLoop(
        codec: MediaCodec,
        extractor: MediaExtractor,
        fps: Double,
        rotation: Int,
        onFrame: suspend (Bitmap, Int, Double, Long) -> Unit
    ) {
        val bufferInfo = MediaCodec.BufferInfo()
        var frameIndex = 0
        var inputDone = false
        var outputDone = false

        while (!outputDone) {
            // Feed compressed samples into the decoder
            if (!inputDone) {
                val inputIdx = codec.dequeueInputBuffer(TIMEOUT_US)
                if (inputIdx >= 0) {
                    val buf = codec.getInputBuffer(inputIdx)!!
                    val size = extractor.readSampleData(buf, 0)
                    if (size < 0) {
                        codec.queueInputBuffer(inputIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        inputDone = true
                    } else {
                        codec.queueInputBuffer(inputIdx, 0, size, extractor.sampleTime, 0)
                        extractor.advance()
                    }
                }
            }

            // Drain decoded frames from the codec
            when (val outputIdx = codec.dequeueOutputBuffer(bufferInfo, TIMEOUT_US)) {
                MediaCodec.INFO_TRY_AGAIN_LATER -> yield()
                MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> Unit
                else -> if (outputIdx >= 0) {
                    val eos = bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    val image = codec.getOutputImage(outputIdx)
                    if (image != null) {
                        val t0 = System.nanoTime()
                        val needed = image.width * image.height
                        if (argbBuffer.size < needed) argbBuffer = IntArray(needed)
                        val raw = image.toArgbBitmap(argbBuffer)
                        image.close()
                        val bitmap = raw.applyRotation(rotation)
                        val captureNs = System.nanoTime() - t0
                        if (frameIndex % 50 == 0) Log.d(DTAG, "decoded frame $frameIndex size=${bitmap.width}x${bitmap.height} rotation=$rotation")
                        onFrame(bitmap, frameIndex, fps, captureNs)
                        frameIndex++
                    } else {
                        Log.w(DTAG, "getOutputImage returned null for outputIdx=$outputIdx, skipping")
                    }
                    codec.releaseOutputBuffer(outputIdx, false)
                    if (eos) outputDone = true
                }
            }
        }

        Log.d(DTAG, "decode complete, $frameIndex frames")
    }

    fun estimateVideoDurationMs(uri: Uri): Long {
        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(context, uri)
        val ms = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
            ?.toLongOrNull() ?: 0L
        retriever.release()
        return ms
    }

    private fun retrieveFps(uri: Uri): Double {
        val retriever = MediaMetadataRetriever()
        retriever.setDataSource(context, uri)
        val fps = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)
            ?.toDoubleOrNull() ?: 30.0
        retriever.release()
        return fps
    }

    override fun close() {}
}

private fun Bitmap.applyRotation(degrees: Int): Bitmap {
    if (degrees == 0) return this
    val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
    return Bitmap.createBitmap(this, 0, 0, width, height, matrix, false)
}

// Converts an Image (YUV_420_888, as returned by MediaCodec.getOutputImage) to ARGB_8888 Bitmap.
// Handles both planar (I420) and semi-planar (NV12/NV21) layouts via uvPixelStride.
// Uses BT.601 limited-range coefficients (standard for H.264/H.265 camera video).
// argbBuf must have capacity >= width*height; it is written in-place to avoid per-frame allocation.
private fun Image.toArgbBitmap(argbBuf: IntArray): Bitmap {
    val yPlane = planes[0]
    val uPlane = planes[1]
    val vPlane = planes[2]
    val yBuf = yPlane.buffer
    val uBuf = uPlane.buffer
    val vBuf = vPlane.buffer
    val yRowStride = yPlane.rowStride
    val uvRowStride = uPlane.rowStride
    val uvPixelStride = uPlane.pixelStride  // 1 = planar (I420), 2 = semi-planar (NV12/NV21)

    val w = width
    val h = height

    for (row in 0 until h) {
        val yBase = row * yRowStride
        val uvBase = (row shr 1) * uvRowStride
        for (col in 0 until w) {
            val y = yBuf.get(yBase + col).toInt() and 0xff
            val uvOffset = uvBase + (col shr 1) * uvPixelStride
            val u = uBuf.get(uvOffset).toInt() and 0xff
            val v = vBuf.get(uvOffset).toInt() and 0xff
            // BT.601 limited range integer approximation
            val c = y - 16
            val d = u - 128
            val e = v - 128
            val r = ((298 * c + 409 * e + 128) shr 8).coerceIn(0, 255)
            val g = ((298 * c - 100 * d - 208 * e + 128) shr 8).coerceIn(0, 255)
            val b = ((298 * c + 516 * d + 128) shr 8).coerceIn(0, 255)
            argbBuf[row * w + col] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
        }
    }

    return Bitmap.createBitmap(argbBuf, w, h, Bitmap.Config.ARGB_8888)
}
