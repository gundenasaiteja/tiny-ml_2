
#include <Arduino.h>
#include <Preferences.h>
#include "model_data.h"
#include "mnist_image.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ============================================================
// Tensor Arena
// ============================================================

constexpr int kTensorArenaSize = 100 * 1024;

alignas(16) uint8_t tensor_arena[kTensorArenaSize];

// ============================================================
// TensorFlow Lite objects
// ============================================================

const tflite::Model* model = nullptr;

tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;


// ============================================================
// Setup
// ============================================================

void setup()
{
    Serial.begin(115200);
    delay(2000);

    Serial.println();
    Serial.println("========================================");
    Serial.println("      MNIST TinyML on ESP32");
    Serial.println("========================================");


    // ========================================================
    // ESP32 MEMORY INFORMATION
    // ========================================================

    Serial.println();
    Serial.println("========================================");
    Serial.println("        ESP32 MEMORY INFORMATION");
    Serial.println("========================================");

    // Flash chip size
    Serial.print("Flash chip size      : ");
    Serial.print(ESP.getFlashChipSize() / 1024.0 / 1024.0, 2);
    Serial.println(" MB");

    // Free heap before TensorFlow Lite
    Serial.print("Free RAM before TFLite: ");
    Serial.print(ESP.getFreeHeap());
    Serial.println(" bytes");

    // Model size
    Serial.print("TFLite model size     : ");
    Serial.print(qat_model_quantized_tflite_len);
    Serial.println(" bytes");

    Serial.print("TFLite model size     : ");
    Serial.print(qat_model_quantized_tflite_len / 1024.0, 2);
    Serial.println(" KB");

    Serial.print("TFLite model size     : ");
    Serial.print(qat_model_quantized_tflite_len / 1024.0 / 1024.0, 4);
    Serial.println(" MB");

    // Tensor arena
    Serial.print("Tensor arena reserved : ");
    Serial.print(kTensorArenaSize);
    Serial.println(" bytes");

    Serial.print("Tensor arena reserved : ");
    Serial.print(kTensorArenaSize / 1024.0, 2);
    Serial.println(" KB");

    Serial.println("========================================");


    // ========================================================
    // LOAD MODEL
    // ========================================================

    model = tflite::GetModel(qat_model_quantized_tflite);

    if (model == nullptr)
    {
        Serial.println("ERROR: Could not load model!");
        return;
    }

    Serial.println();
    Serial.println("Model loaded successfully.");
    
 // ========================================================
 // MODEL OPERATOR AND TENSOR INFORMATION
 // ========================================================

 const auto* subgraph = model->subgraphs()->Get(0);
 const auto* operators = subgraph->operators();
 const auto* tensors = subgraph->tensors();

    Serial.println();
    Serial.println("===== MODEL OPERATORS =====");

    Serial.print("Total operators: ");
    Serial.println(operators->size());

for (unsigned int i = 0; i < operators->size(); i++)
{
    const auto* op = operators->Get(i);

    const auto* opcode =
        model->operator_codes()->Get(op->opcode_index());

    Serial.println();

    Serial.print("Operator ");
    Serial.print(i);
    Serial.print(" : ");

    Serial.println(
        tflite::EnumNameBuiltinOperator(
            opcode->builtin_code()
        )
    );

    // Input tensor IDs
    Serial.print("Input tensor IDs: ");

    for (unsigned int j = 0;
         j < op->inputs()->size(); j++)
    {
        Serial.print(op->inputs()->Get(j));
        Serial.print(" ");
    }

    Serial.println();

    // Output tensor information
    for (unsigned int j = 0;
         j < op->outputs()->size(); j++)
    {
        int tensor_id = op->outputs()->Get(j);

        const auto* tensor =
            tensors->Get(tensor_id);

        Serial.print("Output tensor ID: ");
        Serial.println(tensor_id);

        Serial.print("Data type: ");
        Serial.println(
            tflite::EnumNameTensorType(tensor->type())
        );

        Serial.print("Shape: ");

        int elements = 1;

        for (unsigned int k = 0;
             k < tensor->shape()->size(); k++)
        {
            int dimension = tensor->shape()->Get(k);

            Serial.print(dimension);
            Serial.print(" ");

            elements *= dimension;
        }

        Serial.println();

        Serial.print("Total elements: ");
        Serial.println(elements);

        int bytes_per_element = 0;

        switch (tensor->type())
        {
            case tflite::TensorType_INT8:
            case tflite::TensorType_UINT8:
                bytes_per_element = 1;
                break;

            case tflite::TensorType_INT16:
                bytes_per_element = 2;
                break;

            case tflite::TensorType_FLOAT32:
            case tflite::TensorType_INT32:
                bytes_per_element = 4;
                break;
        }

        Serial.print("Tensor size: ");

        if (bytes_per_element > 0)
        {
            Serial.print(elements * bytes_per_element);
            Serial.println(" bytes");
        }
        else
        {
            Serial.println("Unsupported data type");
        }
    }
}   

 Serial.println("===========================");
    // ========================================================
    // CHECK MODEL VERSION
    // ========================================================

    if (model->version() != TFLITE_SCHEMA_VERSION)
    {
        Serial.print("ERROR: Model schema version = ");
        Serial.println(model->version());

        Serial.print("Expected schema version = ");
        Serial.println(TFLITE_SCHEMA_VERSION);

        return;
    }

    Serial.println("Model schema version OK.");


    // ========================================================
    // REGISTER OPERATORS
    // ========================================================

    static tflite::MicroMutableOpResolver<6> resolver;

    resolver.AddQuantize();
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddReshape();
    resolver.AddFullyConnected();
    resolver.AddDequantize();


    // ========================================================
    // CREATE INTERPRETER
    // ========================================================

    static tflite::MicroInterpreter static_interpreter(
        model,
        resolver,
        tensor_arena,
        kTensorArenaSize
    );

    interpreter = &static_interpreter;


    // ========================================================
    // ALLOCATE TENSORS
    // ========================================================

    Serial.println();
    Serial.println("Allocating TensorFlow Lite tensors...");

    TfLiteStatus status = interpreter->AllocateTensors();

    if (status != kTfLiteOk)
    {
        Serial.println("ERROR: AllocateTensors() failed!");
        return;
    }

    Serial.println("Tensor allocation successful.");


    // ========================================================
    // RAM INFORMATION AFTER TFLITE ALLOCATION
    // ========================================================

    Serial.println();
    Serial.println("========================================");
    Serial.println("       TFLITE RAM INFORMATION");
    Serial.println("========================================");

    Serial.print("Tensor arena reserved : ");
    Serial.print(kTensorArenaSize);
    Serial.println(" bytes");

    Serial.print("Tensor arena reserved : ");
    Serial.print(kTensorArenaSize / 1024.0, 2);
    Serial.println(" KB");

    Serial.print("Free RAM after TFLite : ");
    Serial.print(ESP.getFreeHeap());
    Serial.println(" bytes");

    Serial.print("Free RAM after TFLite : ");
    Serial.print(ESP.getFreeHeap() / 1024.0, 2);
    Serial.println(" KB");

    Serial.println("========================================");


    // ========================================================
    // GET INPUT AND OUTPUT
    // ========================================================

    input = interpreter->input(0);
    output = interpreter->output(0);

    if (input == nullptr)
    {
        Serial.println("ERROR: Input tensor is NULL!");
        return;
    }

    if (output == nullptr)
    {
        Serial.println("ERROR: Output tensor is NULL!");
        return;
    }


    // ========================================================
    // INPUT INFORMATION
    // ========================================================

    Serial.println();
    Serial.println("========================================");
    Serial.println("             INPUT TENSOR");
    Serial.println("========================================");

    Serial.print("Data type : ");
    Serial.println(input->type);

    Serial.print("Bytes     : ");
    Serial.println(input->bytes);

    Serial.print("Dimensions: ");

    for (int i = 0; i < input->dims->size; i++)
    {
        Serial.print(input->dims->data[i]);

        if (i < input->dims->size - 1)
        {
            Serial.print(" x ");
        }
    }

    Serial.println();

    Serial.println("Expected: [1 x 28 x 28 x 1]");
    Serial.println("Type    : FLOAT32");

    Serial.println("========================================");


    // ========================================================
    // OUTPUT INFORMATION
    // ========================================================

    Serial.println();
    Serial.println("========================================");
    Serial.println("            OUTPUT TENSOR");
    Serial.println("========================================");

    Serial.print("Data type : ");
    Serial.println(output->type);

    Serial.print("Bytes     : ");
    Serial.println(output->bytes);

    Serial.print("Dimensions: ");

    for (int i = 0; i < output->dims->size; i++)
    {
        Serial.print(output->dims->data[i]);

        if (i < output->dims->size - 1)
        {
            Serial.print(" x ");
        }
    }

    Serial.println();

    Serial.println("Expected: [1 x 10]");
    Serial.println("Type    : FLOAT32");

    Serial.println("========================================");


    // ========================================================
    // LOAD EXACT MNIST IMAGE
    // ========================================================

    Serial.println();
    Serial.println("Loading exact MNIST test image...");

    for (int i = 0; i < 784; i++)
    {
        input->data.f[i] = mnist_image[i];
    }

    Serial.println("MNIST image loaded.");

    Serial.println();
    Serial.println("First 20 pixel values:");

    for (int i = 0; i < 20; i++)
    {
        Serial.print(input->data.f[i], 6);
        Serial.print(" ");
    }

    Serial.println();


    // ========================================================
    // RUN INFERENCE
    // ========================================================

    Serial.println();
    Serial.println("========================================");
    Serial.println("          RUNNING INFERENCE");
    Serial.println("========================================");

    unsigned long start_time = micros();

    status = interpreter->Invoke();

    unsigned long inference_time = micros() - start_time;

    if (status != kTfLiteOk)
    {
        Serial.println("ERROR: Inference failed!");
        return;
    }

    Serial.println("Inference successful.");

    Serial.print("Inference time: ");
    Serial.print(inference_time);
    Serial.println(" microseconds");


    // ========================================================
    // OUTPUT VALUES
    // ========================================================

    Serial.println();
    Serial.println("========================================");
    Serial.println("           MODEL OUTPUT");
    Serial.println("========================================");

    int predicted = 0;

    float max_value = output->data.f[0];

    for (int i = 0; i < 10; i++)
    {
        float value = output->data.f[i];

        Serial.print("Digit ");
        Serial.print(i);
        Serial.print(" : ");
        Serial.println(value, 6);

        if (value > max_value)
        {
            max_value = value;
            predicted = i;
        }
    }


    // ========================================================
    // FINAL PREDICTION
    // ========================================================

    Serial.println();
    Serial.println("========================================");
    Serial.println("             PREDICTION");
    Serial.println("========================================");

    Serial.print("Predicted digit : ");
    Serial.println(predicted);

    Serial.print("Output value    : ");
    Serial.println(max_value, 6);

    Serial.println("========================================");


    // ========================================================
    // FINAL MEMORY SUMMARY
    // ========================================================

    Serial.println();
    Serial.println("========================================");
    Serial.println("          FINAL MEMORY SUMMARY");
    Serial.println("========================================");

    Serial.print("ESP32 Flash       : ");
    Serial.print(ESP.getFlashChipSize() / 1024.0 / 1024.0, 2);
    Serial.println(" MB");

    Serial.print("TFLite model      : ");
    Serial.print(qat_model_quantized_tflite_len / 1024.0, 2);
    Serial.println(" KB");

    Serial.print("Tensor arena      : ");
    Serial.print(kTensorArenaSize / 1024.0, 2);
    Serial.println(" KB");

    Serial.print("Free RAM now      : ");
    Serial.print(ESP.getFreeHeap() / 1024.0, 2);
    Serial.println(" KB");

    Serial.print("Inference time    : ");
    Serial.print(inference_time);
    Serial.println(" us");

    Serial.println("========================================");
}


// ============================================================
// Loop
// ============================================================

void loop()
{
    // Nothing required.
}
