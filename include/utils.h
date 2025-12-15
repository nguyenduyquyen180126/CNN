#ifndef UTILS_H
#define UTILS_H
#include <stdio.h>
#include <math.h>
#include <iostream>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <vector>
#include <string.h>

#define MAX_ROWS 1000
#define MAX_LINE_LENGTH 1024
#define MAX_COLS 1000


double randn (double mu, double sigma);
void shuffle(int *reference_table, int size);
void createReferTable(int *reference_table, int size);
int isBatchComplete(int dataSetSize, int batchSize, int index);
double ReLU(double x);
double d_ReLU(double x);

#endif
