package com.example.mtk_yolo

import android.content.Context
import android.graphics.Bitmap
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
    private val modelName: String = "yolov5s_biv_float.tflite",
    private val labelsName: String = "labels.txt",
    private val inputSize: Int = 640,
    private val confThreshold: Float = 0.25f,
    private val iouThreshold: Float = 0.45f
) {
    private val labels: List<String> = loadLabels(labelsName)
    private val neuronDelegate: NeuronDelegate = NeuronDelegate(
        NeuronDelegate.Options()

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

        val resized = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
        val input   = bitmapToByteBuffer(resized)

        // Allocate 4D output buffers for all output tensors [1, 255, gridH, gridW]
        val outputBuffers = HashMap<Int, Any>()
        for (i in 0 until interpreter.outputTensorCount) {
            val s = interpreter.getOutputTensor(i).shape()
            outputBuffers[i] = Array(s[0]) { Array(s[1]) { Array(s[2]) { FloatArray(s[3]) } } }
        }

        interpreter.runForMultipleInputsOutputs(arrayOf(input), outputBuffers)

        // --- Diagnostic: print raw value range per output tensor ---
        for (i in 0 until interpreter.outputTensorCount) {
            @Suppress("UNCHECKED_CAST")
            val t = outputBuffers[i] as Array<Array<Array<FloatArray>>>
            var minV = Float.MAX_VALUE; var maxV = -Float.MAX_VALUE
            for (c in t[0].indices) for (y in t[0][c].indices) for (x in t[0][c][y].indices) {
                val v = t[0][c][y][x]; if (v < minV) minV = v; if (v > maxV) maxV = v
            }
            Log.d(TAG, "Output[$i] min=$minV  max=$maxV")
        }
        // -----------------------------------------------------------

        val allDetections = mutableListOf<Detection>()
        for (i in 0 until interpreter.outputTensorCount) {
            @Suppress("UNCHECKED_CAST")
            val tensor = outputBuffers[i] as Array<Array<Array<FloatArray>>>
            val shape  = interpreter.getOutputTensor(i).shape()
            val gridH  = shape[2]
            val gridW  = shape[3]
            val stride = inputSize / gridH    // 8 → 80×80, 16 → 40×40, 32 → 20×20
            val anchorSet = when (stride) {
                8  -> ANCHORS[0]
                16 -> ANCHORS[1]
                else -> ANCHORS[2]
            }
            allDetections += decodeFeatureMap(tensor, anchorSet, gridH, gridW, stride, origW, origH)
        }

        return nms(allDetections)
    }

    // ---------------------------------------------------------------------------
    // YOLOv5 raw feature map decoding
    // tensor shape: [1, 255, gridH, gridW]
    // 255 = 3 anchors × 85 (cx cy w h obj_conf cls×80)
    // ---------------------------------------------------------------------------
    private fun decodeFeatureMap(
        tensor: Array<Array<Array<FloatArray>>>,
        anchorSet: IntArray,
        gridH: Int,
        gridW: Int,
        stride: Int,
        origW: Int,
        origH: Int
    ): List<Detection> {
        val result     = mutableListOf<Detection>()
        val numClasses = 80
        val valPerAnchor = numClasses + 5   // 85

        val scaleX = origW.toFloat() / inputSize
        val scaleY = origH.toFloat() / inputSize

        for (a in 0 until 3) {
            val aw = anchorSet[a * 2].toFloat()
            val ah = anchorSet[a * 2 + 1].toFloat()
            val base = a * valPerAnchor

            for (gy in 0 until gridH) {
                for (gx in 0 until gridW) {
                    val objConf = sigmoid(tensor[0][base + 4][gy][gx])
                    if (objConf < confThreshold) continue

                    var bestClass = -1
                    var bestClassScore = 0f
                    for (c in 0 until numClasses) {
                        val s = sigmoid(tensor[0][base + 5 + c][gy][gx])
                        if (s > bestClassScore) { bestClassScore = s; bestClass = c }
                    }

                    val score = objConf * bestClassScore
                    if (score < confThreshold || bestClass < 0) continue

                    // YOLOv5 box decode
                    val cx = (sigmoid(tensor[0][base + 0][gy][gx]) * 2f - 0.5f + gx) * stride
                    val cy = (sigmoid(tensor[0][base + 1][gy][gx]) * 2f - 0.5f + gy) * stride
                    val bw = sigmoid(tensor[0][base + 2][gy][gx]) * 2f
                    val bh = sigmoid(tensor[0][base + 3][gy][gx]) * 2f
                    val w  = bw * bw * aw
                    val h  = bh * bh * ah

                    result += Detection(
                        classId = bestClass,
                        label   = labels.getOrElse(bestClass) { "cls_$bestClass" },
                        score   = score,
                        x1 = ((cx - w / 2f) * scaleX).coerceIn(0f, origW.toFloat()),
                        y1 = ((cy - h / 2f) * scaleY).coerceIn(0f, origH.toFloat()),
                        x2 = ((cx + w / 2f) * scaleX).coerceIn(0f, origW.toFloat()),
                        y2 = ((cy + h / 2f) * scaleY).coerceIn(0f, origH.toFloat())
                    )
                }
            }
        }
        return result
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

        // YOLOv5s COCO default anchors (pixel values for 640×640 input)
        private val ANCHORS = arrayOf(
            intArrayOf(10, 13,  16,  30,  33,  23),   // stride 8  → P3
            intArrayOf(30, 61,  62,  45,  59, 119),   // stride 16 → P4
            intArrayOf(116, 90, 156, 198, 373, 326)   // stride 32 → P5
        )
    }
}
