#include "conv.h"
#include "tensor.h"
#include <stdlib.h>
int main(){
    srand(time(NULL));

    // Conv conv(32, 32, 3, 3, 32, 1, 1);
    // std::cout<<"Conv weight\n";
    // conv.loadParamToKernel("conv_weights.sequential.csv", "conv_biases.sequential.csv");
    // for(int i = 0; i < conv.numOfKernel; i++){
    //     conv.Kernel[i]->printMatrix();
    // }
    // std::cout<<"Conv bias\n";
    // conv.Bias->printMatrix();
    // Tensor input(32, 32, 3);
    // input.loadFromCSV("conv_1_input.csv");
    // std::cout<<"Input\n";
    // input.printMatrix();
    // std::cout<<input.m<<" "<<input.n<<" "<<input.p<<"\n";
    // conv.forward(&input);
    // std::cout<<"Output\n\n\n\n";
    // conv.Output->printMatrix();
    // Tensor expected_output(32, 32, 32);
    // expected_output.loadFromCSV("conv_1_output.csv");
    // Tensor diff = expected_output.subMatrix(conv.Output);
    // std::cout<<"Diff\n";
    // diff.printMatrix();
    // return 0;
    Conv conv(5, 5, 3, 3, 2, 0, 1);
    Tensor input(5, 5, 3);
    // Test input layer
    input.addNum(1.0);
    std::cout<<"Input Tensor:\n";
    input.printMatrix();
    std::cout<<"Conv Weights and Biases:\n";
    for(int i = 0; i < conv.numOfKernel; i++){
        std::cout<<"Kernel "<<i<<" :\n";
        conv.Kernel[i]->printMatrix();
    }
    std::cout<<"Biases:\n";
    conv.Bias->printMatrix();
    Tensor* output = conv.forward(&input);
    std::cout<<"Output Tensor:\n";
    output->printMatrix();
    return 0;
}