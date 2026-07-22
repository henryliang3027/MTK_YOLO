plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.example.mtk_yolov8"
    compileSdk {
        version = release(36)
    }

    defaultConfig {
        applicationId = "com.example.mtk_yolov8"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    buildFeatures {
        viewBinding = true
    }

    // Prevent Gradle from compressing model files (AssetFileDescriptor/mmap requires uncompressed entries)
    androidResources {
        noCompress += listOf("tflite", "dla")
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.material)
    implementation(libs.androidx.constraintlayout)


    // MediaTek NeuronPilot (Android S/T/U/V + NeuronDelegate for NPU acceleration)
    implementation(files("libs/Android_V_neuropilot_240408.aar"))
//    implementation(files("libs/Android_T_neuropilot_220728.aar"))

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
}