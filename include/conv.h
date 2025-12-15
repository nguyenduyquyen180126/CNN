#ifndef CONV_H
#define CONV_H
#include "tensor.h"
#include "utils.h"
#include <vector>
class Conv{
public:
    int heightInput, widthInput, depthInput, kernelSize, numOfKernel, padding, stride;
    int heightOutput, widthOutput, depthOutput;
    Tensor *Input;
    std::vector<Tensor *>Kernel;
    Tensor *Output;
    Tensor *dL_dB;
    Tensor *dL_dW;
    Tensor *dL_dX;
    Tensor *Bias;
    Conv(int heightInout, int widthInput, int depthInput, int kernelSize, int numOfKernel, int padding, int stride);
    Tensor *forward(Tensor *input);
    // Tensor *backward(Tensor *dL_dA);
    void loadParamToKernel(const char* weightsFile, const char* biasFile);
    ~Conv();
};
#endif