#include "../include/tensor.h"
Tensor::Tensor(int numOfElement){
    m = numOfElement;
    size = numOfElement;
    this->dat = new double[numOfElement];
    for(int i=0; i<size; i++){
        dat[i] = 0.0;
    }
}
Tensor::Tensor(int numOfRow, int numOfCol){
    m = numOfRow;
    n = numOfCol;
    size = numOfCol*numOfRow;
    this->dat = new double[numOfCol*numOfRow];
    for(int i=0; i<size; i++){
        dat[i] = 0.0;
    }
    
}
Tensor::Tensor(int height, int width, int depth){
    m = height;
    n = width;
    p = depth;
    size = height*width*depth;
    this->dat = new double[height*width*depth];
    for(int i=0; i<size; i++){
        dat[i] = 0.0;
    }
}
Tensor::Tensor(int height, int width, int depth, int channel){
    m = height;
    n = width;
    p = depth;
    q = channel;
    size = height*width*depth*channel;
    this->dat = new double[height*width*depth*channel];
    for(int i=0; i<size; i++){
        dat[i] = 0.0;
    }
}
Tensor::~Tensor(){
    delete[] this->dat;
}
void Tensor::addNum(double num){
    for(int i=0; i<this->size; i++){
        dat[i] += num;
    }
}
Tensor Tensor::mul2dMatrix(Tensor *mat){
    assert(this->n == mat->m);
    Tensor ans(this->m, mat->n);
    for(int i=0; i<this->m; i++){
        for(int j=0; j<mat->n; j++){
            double sum = 0.0;
            for(int k=0; k<this->n; k++){
                sum += getVal(i, k) * mat->getVal(k, j);
            }
            ans.assginVal(i, j, sum);
        }
    }
    return ans;
}
double Tensor::getVal(int x){
    return this->dat[x];
}
double Tensor::getVal(int x, int y){
    return this->dat[x*this->n + y];
}
double Tensor::getVal(int x, int y, int z){
    return this->dat[z*(m*n) + x*n + y];
}
double Tensor::getVal(int a, int b, int depth, int channel){
    return this->dat[channel*(m*n*q) + depth*(m*n) + a*n + b];
}
void Tensor::assginVal(int x, double val){
    this->dat[x] = val;
}
void Tensor::assginVal(int x, int y, double val){
    this->dat[x*this->n + y] = val;
}
void Tensor::assginVal(int x, int y, int z, double val){
    assert(z*(this->m*this->n) < this->size);
    this->dat[z*(this->m*this->n) + x*n + y] = val;
}
void Tensor::assginVal(int a, int b, int depth, int channel, double val){
    assert(channel*(m*n*q) + depth*(m*n) + a*n + b < this->size);
    this->dat[channel*(m*n*q) + depth*(m*n) + a*n + b] = val;
}
Tensor Tensor::transposeMatrix(){
    Tensor temp(this->n, this->m); 
    
    for(int i=0; i < this->m; i++){ // i: hàng của A
        for(int j=0; j < this->n; j++){ // j: cột của A
            
            double value = this->getVal(i, j); 
            
            temp.assginVal(j, i, value); 
        }
    }
    return temp;
}
void Tensor::addMatToMat(Tensor *a){
    assert(this->size == a->size );
    for(int i=0; i<a->size; i++){
        this->dat[i] += a->dat[i];
    }
}
void Tensor::printMatrix(){
    assert(this);
    for(int ch = 0; ch < this->q; ch++){
        for(int d = 0; d < this->p; d++){
            std::cout<<"Channel "<<ch<<", Depth "<<d<<":\n";
            for(int i = 0; i < this->m; i++){
                for(int j = 0; j < this->n; j++){
                    printf("%8.4f ", this->getVal(i, j, d, ch));
                }
                std::cout<<"\n";
            }
            std::cout<<"\n";
        }
    }
}
Tensor::Tensor(const Tensor &other){
    this->m = other.m;
    this->n = other.n;
    this->p = other.p;
    this->q = other.q;
    this->size = other.size;

    this->dat = new double[size];
    for(int i=0; i<size; i++){
        this->dat[i] = other.dat[i];
    }
}
Tensor& Tensor::operator=(const Tensor &other){
    if(this == &other) return *this;

    delete[] this->dat;

    this->m = other.m;
    this->n = other.n;
    this->p = other.p;
    this->q = other.q;
    this->size = other.size;

    this->dat = new double[size];
    for(int i=0; i<size; i++){
        this->dat[i] = other.dat[i];
    }

    return *this;
}
Tensor Tensor::subMatrix(Tensor *a){
    assert(this->size == a->size);
    Tensor ans(this->m, this->n, this->p, this->q);
    for(int i = 0; i < this->size; i++){
        ans.dat[i] = this->dat[i] - a->dat[i];
    }
    return ans;
}
void Tensor::padding(Tensor *des, int padding){
    int new_height = this->m + 2 * padding;
    int new_width = this->n + 2 * padding;
    int depth = this->p;
    for(int d = 0; d < depth; d++){
        for(int h = 0; h < this->m; h++){
            for(int w = 0; w < this->n; w++){
                int h_temp = h + padding;
                int w_temp = w + padding;
                double val = this->getVal(h, w, d);
                des->assginVal(h_temp, w_temp, d, val);
            }
        }
    }
}
void Tensor::conv(Tensor *filter, Tensor *des, int stride){
    for(int i_out = 0; i_out < des->m; i_out++){
        for(int j_out = 0; j_out < des->n; j_out++){
            int x_start = i_out * stride; 
            int y_start = j_out * stride;
            double sum = 0.0;
            for(int i_k = 0; i_k < filter->m; i_k++){
                for(int j_k = 0; j_k < filter->n; j_k++){
                    int i_coord = x_start + i_k;
                    int j_coord = y_start + j_k;
                    double w = filter->getVal(i_k, j_k);
                    double x = this->getVal(i_coord, j_coord);
                    sum += x*w;
                }
            }
            des->assginVal(i_out, j_out, sum);
        }
    }
}

void Tensor::conv3D(Tensor *filter, Tensor *des, int stride, double bias) {
    for(int depth = 0; depth < filter->p; depth++){
        for(int i_out = 0; i_out < des->m; i_out++){
            for(int j_out = 0; j_out < des->n; j_out++){
                int x_start = i_out * stride; 
                int y_start = j_out * stride;
                double sum = 0.0;
                for(int i_k = 0; i_k < filter->m; i_k++){
                    for(int j_k = 0; j_k < filter->n; j_k++){
                        int i_coord = x_start + i_k;
                        int j_coord = y_start + j_k;
                        double w = filter->getVal(i_k, j_k, depth);
                        double x = this->getVal(i_coord, j_coord, depth);
                        sum += x*w;
                    }
                }
                sum += bias;
                des->assginVal(i_out, j_out, depth, sum);
            }
        }
    }
}
void Tensor::addMatrix(Tensor *a){
    assert(this->size == a->size);
    for(int i = 0; i < this->size; i++){
        this->dat[i] += a->dat[i];
    }
}
void Tensor::loadFromCSV(const char* filename){
    FILE *fp = fopen(filename, "r");
    if(!fp){
        perror("Lỗi mở file");
        exit(1);
    }
    // Read the CSV first line to get dimensions "D, H, W"
    int dims[3];
    char line[MAX_LINE_LENGTH];
    if(fgets(line, sizeof(line), fp)){
        char *token = strtok(line, ",");
        int i = 0;
        while(token != NULL && i < 4){
            dims[i] = atoi(token);
            token = strtok(NULL, ",");
            i++;
        }   
    }
    int expected_size = 1;
    for(int i = 0; i < 3; i++){
        expected_size *= dims[i];   
    }
    std::cout<<"Expected size: "<<expected_size<<", Tensor size: "<<this->size<<"\n";
    if(expected_size != this->size){
        std::cerr << "Kích thước tensor không khớp với dữ liệu trong file CSV" << std::endl;
        fclose(fp);
        exit(1);;
    }
    int index = 0;
    while(fgets(line, sizeof(line), fp)){
        char *token = strtok(line, ",");
        while(token != NULL){
            if(index < this->size){
                this->dat[index] = atof(token);
                index++;
            }
            token = strtok(NULL, ",");
        }
    }
    fclose(fp);
}