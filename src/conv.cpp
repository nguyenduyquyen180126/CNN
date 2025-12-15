#include "../include/conv.h"
Conv::Conv(int heightInput, int widthInput, int depthInput, int kernelSize, int numOfKernel, int padding, int stride){
    this->depthInput = depthInput;
    this->heightInput = heightInput;
    this->widthInput = widthInput;
    this->kernelSize = kernelSize;
    this->numOfKernel = numOfKernel;
    this->padding = padding;
    this->stride = stride;
    this->heightOutput = (heightInput - kernelSize + 2*padding)/stride + 1;
    this->widthOutput = (widthInput - kernelSize + 2*padding)/stride + 1;
    this->depthOutput = numOfKernel;

    Input = new Tensor(heightInput, widthInput, depthInput);
    for(int i = 0; i < this->numOfKernel; i++){
        Tensor *temp = new Tensor(kernelSize, kernelSize, depthInput);
        for(int i = 0; i < temp->size; i++){
            temp->dat[i] = randn(0, 0.5);
        }
        Kernel.push_back(temp);
    }
    Output = new Tensor(heightOutput, widthOutput, depthOutput);
    dL_dB = new Tensor(depthOutput);
    dL_dW = new Tensor(kernelSize, kernelSize, kernelSize, numOfKernel);
    dL_dX = new Tensor(heightInput, widthInput, depthInput);
    Bias = new Tensor(depthOutput);
}
Tensor* Conv::forward(Tensor* input) {
    Tensor paddedInput(input->m + 2*padding, input->n + 2*padding, input->p);
    input->padding(&paddedInput, this->padding);
    Tensor result(this->heightOutput, this->widthOutput, this->numOfKernel);
    for (int k = 0; k < this->numOfKernel; k++){
        Tensor outputSlice(this->heightOutput, this->widthOutput, 1);
        paddedInput.conv3D(Kernel[k], &outputSlice, this->stride, this->Bias->dat[k]);
        for(int h = 0; h < this->heightOutput; h++){
            for(int w = 0; w < this->widthOutput; w++){
                double val = outputSlice.getVal(h, w, 0);
                Output->assginVal(h, w, k, val); 
            }
        }
    }
    return Output;  
}

// Tensor* Conv::backward(Tensor* dL_dA) {
    
// }
Conv::~Conv() {
    delete Input;
    for(int i = 0; i < Kernel.size(); i++){
        delete Kernel[i];
    }
    delete Output;
    delete dL_dB;
    delete dL_dW;
    delete dL_dX;
    delete Bias;
}
void Conv::loadParamToKernel(const char* weightsFile, const char* biasFile){
    // Load weights
    FILE *fp_weights = fopen(weightsFile, "r");
    if(!fp_weights){
        perror("Error opening weights file");
        exit(1);
    }
    // Read the first line to get dimensions
    int dims[4];
    for(int i = 0; i < 4; i++){
        fscanf(fp_weights, "%d,", &dims[i]);
    }
    int out_channels = dims[0];
    int in_channels = dims[1];
    int kernel_height = dims[2];
    int kernel_width = dims[3];
    for(int k = 0; k < out_channels; k++){
        for(int c = 0; c < in_channels; c++){
            for(int i = 0; i < kernel_height; i++){
                for(int j = 0; j < kernel_width; j++){
                    double val;
                    fscanf(fp_weights, "%lf,", &val);
                    Kernel[k]->assginVal(i, j, c, val);
                }
            }
        }
    }
    fclose(fp_weights);

    // Load biases
    FILE *fp_bias = fopen(biasFile, "r");
    if(!fp_bias){
        perror("Error opening bias file");
        exit(1);
    }
    // Read the first line to get dimensions
    int bias_dim;
    fscanf(fp_bias, "%d", &bias_dim);
    for(int k = 0; k < bias_dim; k++){
        double val;
        fscanf(fp_bias, "%lf", &val);
        Bias->assginVal(k, val);
    }
    fclose(fp_bias);
}