package com.example.mtk_yolov8

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var detections: List<Detection> = emptyList()
    private var imageWidth  = 1
    private var imageHeight = 1

    private val boxPaint = Paint().apply {
        style       = Paint.Style.STROKE
        strokeWidth = 4f
        color       = Color.RED
        isAntiAlias = true
    }
    private val labelBgPaint = Paint().apply {
        style = Paint.Style.FILL
        color = Color.argb(180, 220, 0, 0)
    }
    private val labelTextPaint = Paint().apply {
        color       = Color.WHITE
        textSize    = 38f
        isAntiAlias = true
    }

    /** Call from UI thread after detection finishes. */
    fun setDetections(list: List<Detection>, imgW: Int, imgH: Int) {
        detections  = list
        imageWidth  = imgW
        imageHeight = imgH
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (detections.isEmpty()) return

        // The ImageView uses fitCenter, so the image is uniformly scaled and letterboxed
        // within the view; mirror that math here so boxes line up with the displayed image.
        val scale  = minOf(width.toFloat() / imageWidth, height.toFloat() / imageHeight)
        val offX   = (width  - imageWidth  * scale) / 2f
        val offY   = (height - imageHeight * scale) / 2f

        for (d in detections) {
            val rect = RectF(
                d.x1 * scale + offX, d.y1 * scale + offY,
                d.x2 * scale + offX, d.y2 * scale + offY
            )
            boxPaint.color = d.color
            canvas.drawRect(rect, boxPaint)

            val text      = "${d.label} ${"%.2f".format(d.score)}"
            val textW     = labelTextPaint.measureText(text)
            val textH     = labelTextPaint.textSize
            val labelRect = RectF(rect.left, rect.top - textH - 4f, rect.left + textW + 8f, rect.top)
            labelBgPaint.color = Color.argb(180,
                Color.red(d.color), Color.green(d.color), Color.blue(d.color))
            canvas.drawRect(labelRect, labelBgPaint)
            canvas.drawText(text, rect.left + 4f, rect.top - 6f, labelTextPaint)
        }
    }
}
