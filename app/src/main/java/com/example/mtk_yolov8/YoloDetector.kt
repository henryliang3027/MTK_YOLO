package com.example.mtk_yolov8

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.os.Build
import android.util.Log
import com.mediatek.neuropilot_V.Interpreter
import com.mediatek.neuropilot_V.neuron.NeuronDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

class YoloDetector(
    private val context: Context,
    private val modelName: String = "yolov8s_bottle_mtk_n6_fp32.tflite",
    private val labelsName: String = "bottle_labels.txt",
    private val inputSize: Int = 640,
    private val confThreshold: Float = 0.25f,
    private val iouThreshold: Float = 0.45f,
    private val boxColor: Int = Color.RED
) {
    private val labels: List<String> = loadLabels(labelsName)
    private val neuronDelegate: NeuronDelegate = NeuronDelegate(
        NeuronDelegate.Options()
            .setExecutionPrioriy(NeuronDelegate.Options.EXECUTION_PRIORITY_HIGH)
            .setEnableLowLatency(true)
            .setCacheDir(context.cacheDir.absolutePath)

    )
    private val interpreter: Interpreter

    init {
        val options = Interpreter.Options().apply {
            addDelegate(neuronDelegate)
        }
        interpreter = Interpreter(loadModelFile(modelName), options)

        Log.d(TAG, "Android API: ${Build.VERSION.SDK_INT}")
        val numOutputs = interpreter.outputTensorCount
        Log.d(TAG, "Input  shape: ${interpreter.getInputTensor(0).shape().contentToString()}")
        for (i in 0 until numOutputs) {
            Log.d(TAG, "Output[$i] shape: ${interpreter.getOutputTensor(i).shape().contentToString()}")
        }
    }

    fun close() {
        interpreter.close()
        neuronDelegate.close()
    }

    fun detect(bitmap: Bitmap): List<Detection> {
        val origW = bitmap.width
        val origH = bitmap.height

        // Letterbox resize: preserve aspect ratio, pad remainder with gray (114,114,114)
        val scale = min(inputSize.toFloat() / origW, inputSize.toFloat() / origH)
        val newW  = (origW * scale).toInt()
        val newH  = (origH * scale).toInt()
        val padX  = (inputSize - newW) / 2f
        val padY  = (inputSize - newH) / 2f

        val letterboxed = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        Canvas(letterboxed).apply {
            drawColor(Color.rgb(114, 114, 114))
            drawBitmap(Bitmap.createScaledBitmap(bitmap, newW, newH, true), padX, padY, null)
        }
        val input = bitmapToByteBuffer(letterboxed)

        // Allocate output buffers: 4D [1,C,H,W] or 3D [1,C,N] depending on model
        val outputBuffers = HashMap<Int, Any>()
        for (i in 0 until interpreter.outputTensorCount) {
            val s = interpreter.getOutputTensor(i).shape()
            outputBuffers[i] = when (s.size) {
                4 -> Array(s[0]) { Array(s[1]) { Array(s[2]) { FloatArray(s[3]) } } }
                3 -> Array(s[0]) { Array(s[1]) { FloatArray(s[2]) } }
                else -> throw IllegalStateException("Unsupported output tensor rank: ${s.size}")
            }
        }

        val inferenceStart = System.currentTimeMillis()
        interpreter.runForMultipleInputsOutputs(arrayOf(input), outputBuffers)
        val inferenceMs = System.currentTimeMillis() - inferenceStart
        Log.d(TAG, "Inference time: ${inferenceMs}ms")

        val allDetections = mutableListOf<Detection>()
        for (i in 0 until interpreter.outputTensorCount) {
            val shape = interpreter.getOutputTensor(i).shape()
            if (shape.size == 4) {
                // 4D: [1, 64+numClasses, gridH, gridW] — DFL per feature-level output
                @Suppress("UNCHECKED_CAST")
                val tensor     = outputBuffers[i] as Array<Array<Array<FloatArray>>>
                val numClasses = shape[1] - 64
                val gridH      = shape[2]
                val gridW      = shape[3]
                val stride     = inputSize / gridH
                allDetections += decodeFeatureMap(
                    tensor, numClasses, gridH, gridW, stride,
                    origW, origH, scale, padX, padY
                )
            } else {
                // 3D: [1, 4+numClasses, numAnchors] — combined decoded output
                @Suppress("UNCHECKED_CAST")
                val tensor      = outputBuffers[i] as Array<Array<FloatArray>>
                val numChannels = shape[1]
                val numAnchors  = shape[2]
                allDetections += decodeOutput3D(
                    tensor, numAnchors, numChannels,
                    origW, origH, scale, padX, padY
                )
            }
        }

        return nms(allDetections)
    }

    // ---------------------------------------------------------------------------
    // YOLOv8 DFL feature map decoding
    // tensor shape: [1, 64+numClasses, gridH, gridW]
    // 64 = DFL box (channels 0–63, 16 bins × 4 directions l/t/r/b)
    // class logits at channels 64..(64+numClasses-1)
    // ---------------------------------------------------------------------------
    private fun decodeFeatureMap(
        tensor: Array<Array<Array<FloatArray>>>,
        numClasses: Int,
        gridH: Int,
        gridW: Int,
        stride: Int,
        origW: Int,
        origH: Int,
        scale: Float,
        padX: Float,
        padY: Float
    ): List<Detection> {
        val result = mutableListOf<Detection>()

        for (gy in 0 until gridH) {
            for (gx in 0 until gridW) {
                // Class logits at channels 64..(64+numClasses-1)
                var bestClass = -1
                var bestScore = 0f
                for (c in 0 until numClasses) {
                    val s = sigmoid(tensor[0][64 + c][gy][gx])
                    if (s > bestScore) { bestScore = s; bestClass = c }
                }
                if (bestScore < confThreshold || bestClass < 0) continue

                // DFL box decode: channels 0–15=left, 16–31=top, 32–47=right, 48–63=bottom
                // softmax expected value over 16 bins → distance in grid units → × stride → pixels
                val distL = dflExpectedValue(tensor, ch =  0, gy, gx) * stride
                val distT = dflExpectedValue(tensor, ch = 16, gy, gx) * stride
                val distR = dflExpectedValue(tensor, ch = 32, gy, gx) * stride
                val distB = dflExpectedValue(tensor, ch = 48, gy, gx) * stride

                // Anchor point = grid cell centre in letterboxed-image pixels
                val anchorX = (gx + 0.5f) * stride
                val anchorY = (gy + 0.5f) * stride

                // Invert letterbox transform: remove padding then divide by scale
                val x1 = ((anchorX - distL - padX) / scale).coerceIn(0f, origW.toFloat())
                val y1 = ((anchorY - distT - padY) / scale).coerceIn(0f, origH.toFloat())
                val x2 = ((anchorX + distR - padX) / scale).coerceIn(0f, origW.toFloat())
                val y2 = ((anchorY + distB - padY) / scale).coerceIn(0f, origH.toFloat())

                result += Detection(
                    classId = bestClass,
                    label   = labels.getOrElse(bestClass) { "cls_$bestClass" },
                    score   = bestScore,
                    x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                    color   = boxColor
                )
            }
        }
        return result
    }

    // ---------------------------------------------------------------------------
    // 3D combined output decoding: [1, 4+numClasses, numAnchors]
    // channels 0-3: cx, cy, w, h in letterboxed-image pixel coordinates
    // channels 4..: class logits (sigmoid applied here)
    // ---------------------------------------------------------------------------
    private fun decodeOutput3D(
        tensor: Array<Array<FloatArray>>,
        numAnchors: Int,
        numChannels: Int,
        origW: Int,
        origH: Int,
        scale: Float,
        padX: Float,
        padY: Float
    ): List<Detection> {
        val result = mutableListOf<Detection>()
        val numClasses = numChannels - 4

        for (a in 0 until numAnchors) {
            var bestClass = -1
            var bestScore = 0f
            for (c in 0 until numClasses) {
                val s = sigmoid(tensor[0][4 + c][a])
                if (s > bestScore) { bestScore = s; bestClass = c }
            }
            if (bestScore < confThreshold || bestClass < 0) continue

            val cx = tensor[0][0][a]
            val cy = tensor[0][1][a]
            val w  = tensor[0][2][a]
            val h  = tensor[0][3][a]

            val x1 = ((cx - w / 2f - padX) / scale).coerceIn(0f, origW.toFloat())
            val y1 = ((cy - h / 2f - padY) / scale).coerceIn(0f, origH.toFloat())
            val x2 = ((cx + w / 2f - padX) / scale).coerceIn(0f, origW.toFloat())
            val y2 = ((cy + h / 2f - padY) / scale).coerceIn(0f, origH.toFloat())

            result += Detection(
                classId = bestClass,
                label   = labels.getOrElse(bestClass) { "cls_$bestClass" },
                score   = bestScore,
                x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                color   = boxColor
            )
        }
        return result
    }

    // Numerically stable softmax expected value over 16 DFL bins
    // starting at channel `ch` for grid position (gy, gx)
    private fun dflExpectedValue(
        tensor: Array<Array<Array<FloatArray>>>,
        ch: Int, gy: Int, gx: Int
    ): Float {
        var maxVal = tensor[0][ch][gy][gx]
        for (i in 1 until 16) {
            val v = tensor[0][ch + i][gy][gx]
            if (v > maxVal) maxVal = v
        }
        var sumExp = 0f
        var result = 0f
        for (i in 0 until 16) {
            val e = exp(tensor[0][ch + i][gy][gx] - maxVal)
            sumExp += e
            result += i * e
        }
        return result / sumExp
    }

    // ---------------------------------------------------------------------------
    // Non-Maximum Suppression (per-class)
    // ---------------------------------------------------------------------------
    private fun nms(detections: List<Detection>): List<Detection> {
        val sorted   = detections.sortedByDescending { it.score }.toMutableList()
        val selected = mutableListOf<Detection>()
        while (sorted.isNotEmpty()) {
            val first = sorted.removeAt(0)
            selected += first
            sorted.retainAll { d ->
                !(d.classId == first.classId && iou(first, d) > iouThreshold)
            }
        }
        return selected
    }

    private fun iou(a: Detection, b: Detection): Float {
        val ix1 = max(a.x1, b.x1); val iy1 = max(a.y1, b.y1)
        val ix2 = min(a.x2, b.x2); val iy2 = min(a.y2, b.y2)
        val inter = max(0f, ix2 - ix1) * max(0f, iy2 - iy1)
        val areaA = (a.x2 - a.x1) * (a.y2 - a.y1)
        val areaB = (b.x2 - b.x1) * (b.y2 - b.y1)
        return inter / (areaA + areaB - inter + 1e-6f)
    }

    // ---------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------
    private fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))

    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        // Model input is NCHW [1, 3, 640, 640]: all-R, then all-G, then all-B
        val buf = ByteBuffer.allocateDirect(1 * 3 * inputSize * inputSize * 4)
        buf.order(ByteOrder.nativeOrder())
        val pixels = IntArray(inputSize * inputSize)
        bitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        for (px in pixels) buf.putFloat(Color.red(px)   / 255f)
        for (px in pixels) buf.putFloat(Color.green(px) / 255f)
        for (px in pixels) buf.putFloat(Color.blue(px)  / 255f)
        buf.rewind()
        return buf
    }

    private fun loadLabels(name: String): List<String> =
        context.assets.open(name).bufferedReader().readLines()

    private fun loadModelFile(name: String): ByteBuffer {
        val afd = context.assets.openFd(name)
        return FileInputStream(afd.fileDescriptor).use { fis ->
            fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    companion object {
        private const val TAG = "YoloDetector"
    }
}
