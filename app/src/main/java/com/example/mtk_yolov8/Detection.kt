package com.example.mtk_yolov8

import android.graphics.Color

data class Detection(
    val classId: Int,
    val label: String,
    val score: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val color: Int = Color.RED
)
