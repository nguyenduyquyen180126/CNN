#ifndef TENSOR_H
#define TENSOR_H
#include <iostream>
#include <vector>
#include <cassert>
#include <stdlib.h>
#include <string.h>
#define MAX_LINE_LENGTH 1024


class Tensor{
public:
    int m = 1,n = 1,p = 1,q = 1;
    int size;
    double *dat;
    Tensor(int numOfElement);
    Tensor(int numOfRow, int numOfCol);
    Tensor(int height, int width, int depth);
    Tensor(int height, int width, int depth, int channel);
    Tensor(const Tensor &other);
    Tensor& operator=(const Tensor &other);
    ~Tensor();
    void addNum(double num);
    Tensor mul2dMatrix(Tensor *mat);
    double getVal(int x);
    double getVal(int x, int y);
    double getVal(int x, int y, int z);
    double getVal(int a, int b, int depth, int channel);
    void assginVal(int x, double val);
    void assginVal(int x, int y, double val);
    void assginVal(int x, int y, int z, double val);
    void assginVal(int a, int b, int depth, int channel, double val);
    Tensor transposeMatrix();
    void addMatToMat(Tensor *a);
    void printMatrix();
    Tensor subMatrix(Tensor *a);
    void padding(Tensor *des, int padding);
    void conv(Tensor *filter, Tensor *des, int stride);
    void addMatrix(Tensor *a);
    void conv3D(Tensor *filter, Tensor *des, int stride, double bias);
    void loadFromCSV(const char* filename);
};
#endif