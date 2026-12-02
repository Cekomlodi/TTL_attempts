#include <iostream>
#include <iomanip>
#include <cmath>
#include <complex>
#include <fftw3.h>
#include <iostream>


/*
note: I figured a lot of this out in python first, so some comments are python functions
in order for me to understand what I am trying to build
*/

using namespace std;

typedef complex<double> cd;
const cd i(0.0, 1.0);

double vd4(double x){
    return (x*x*x*x)*(35-84*x+70*x*x-20*x*x*x);
}

//courtesy of the fastest fourier transform in the west (might rearrange so the plan isnt rerun so many times?)
void rfft(const double* in, cd* out, int n){
    double* work = new double[n];
    for (int i = 0; i < n; i++){
        work[i] = in[i];
    }
    fftw_plan plan = fftw_plan_dft_r2c_1d(n, work, reinterpret_cast<fftw_complex*>(out), FFTW_ESTIMATE);
    fftw_execute(plan);
    
    fftw_destroy_plan(plan);
    delete[] work;
}

void ifft(const cd* in, cd* out, int n){
    cd* work = new cd[n];
    for (int i = 0; i < n; i++){
        work[i] = in[i];
    }
    fftw_plan plan = fftw_plan_dft_1d(n, reinterpret_cast<fftw_complex*>(work), reinterpret_cast<fftw_complex*>(out), FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(plan);

    for (int i=0; i < n; i++){
        out[i] /= n; //renormalize
    }
    
    fftw_destroy_plan(plan);
    delete[] work;
}

//WDM window function
void meyer_window(int Nf, int Nt, double deltat, double* wind){ //wind needs to be Nt long
    //compute the window
    double deltaF = 1/(2*Nf*deltat);
    double f[Nt];//np.linspace(-deltaF,deltaF-(2*deltaF/Nt), Nt)
        for(int i = 0; i < Nt; i++){
            f[i] = -deltaF+i*(2*deltaF/Nt);
        }
    double a = deltaF/4;
    double b = deltaF/2;
    double phi = 0;
    //double wind[Nt];

    for(int i = 0; i<Nt;i++){
        if (abs(f[i]) < a) {
            phi = 1;
        }else if (a <= fabs(f[i]) && fabs(f[i]) < (a+b)){
            phi = cos((M_PI/2)*vd4((fabs(f[i])-a)/(b))) ;
        }else {
            phi = 0;
        };
        wind[i] = (1/sqrt(deltaF))*phi;
    };
}

//time to WDM tranform
void TtoWDM(double* x, int Nf, int Nt, double deltat, double* w, double* wind){ 
    //start the transform
    int N = Nt*Nf;
    int Nout = N/2+1;
    cd X[Nout]; //change length to math data
    rfft(x, X, N);

    double kappa = sqrt(2.0)/Nf;

    for(int m = 0; m < Nf+1; m++){
        cd u[Nt], z;

        for(int k = 0; k<Nt; k++){
            double l = k+(m-1.0)*(Nt/2.0);
            if (l<0) {
                z = conj(X[-1*(int)l]); //figure out conjugates
            }else if (l > N/2){
                z = conj(X[N-(int)l]);
            }else{
                z = X[(int)l];
            }
            u[k] = z*wind[k];
        };
        cd y[Nt];// = ifft(u);
        ifft(u, y, Nt);

        for (int n = 0; n < Nt; n++){
            if ((m == 0 || m == Nf) && ((m+n) % 2 == 1)){
                w[m*Nt+n] = 0;
            }else{
                cd cstar = ((m+n) & 1 ? -1.0*i : 1.0);
                w[m*Nt+n] = kappa*pow(-1, m*n) * real(cstar*y[n]);
            };
        };
    };
    for (int i = 0; i<Nt; i++){
        w[0*Nt+i] = w[0*Nt+i]/sqrt(2);
        w[Nf*Nt+i] = w[Nf*Nt+i]/sqrt(2);
    };
};

//Build the finite impulse response in WDM to convert from frequency Cov
void FIR(int nf, int nt, double deltat, double* W, double* wind){
    int size = nf*nt;
    double WDM[(nf+1)*nt];
    double Pulse[size];

    //zero pulse array
    for(int p = 0; p<size; p++){
        Pulse[p] = 0.0;
    }

    for(int i = 0; i<size; i++){
        
        Pulse[i] = 1.0;
        TtoWDM(Pulse, nf, nt, deltat, WDM, wind);
        Pulse[i] = 0;

        //pack the two half rows (without calling an extra function hopefully)
        for(int k = 0; k<nt; k+=2){
            WDM[k+1] += WDM[nf * nt + k];

        }
        for (int r = 0; r < size; r++) {
            W[r * size + i] = WDM[r];
        }
    }
}

//PSD generator function to simulate time-frequency varying data
double S(double f, double t){
    double fcy = 2e-4;
    double f0 = 1e-3;
    return ((sin(2*M_PI*fcy*t)+2)/(((f/f0)*(f/f0))+1));
}

//flat matrix multiplication
void MatrixMult(double* A, double* B, double* Out, int rows, int inner, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            double sum = 0.0;
            for (int k = 0; k < inner; k++) { //[rows x inner]x[inner x cols] => [rows x cols]
                sum += A[i * inner + k] * B[k * cols + j];
            }
            Out[i * cols + j] = sum;
        }
    }
}

//flat matrix transposing
void Transpose(int row, int col, double* Out, double* In){
    for(int i = 0;i<row;i++){
        for(int j = 0; j<col; j++){
            Out[i * col + j] = In[j * row + i];
        };
    };
}

//WDM covariance calculation
void WDM_cov(int nf, int nt, double* t, double* W, double* WDM_COV){
    //t needs to be one of those linspace equivelents
    int n = nt*nf;                    // t.shape[0]
    double dt = t[1] - t[0];          
    int nfreq = n / 2 + 1;

    double freq[nfreq];
    for (int k = 0; k < nfreq; k++) {
        freq[k] = k / (n * dt);
    }
    double df = freq[1]-freq[0];
    double* psd_grid = new double[n*nfreq];

    for(int i = 0; i<n; i++){
        for(int j = 0; j<nfreq; j++){
            psd_grid[i * nfreq + j] = sqrt(df * S(freq[j], t[i]));
        }
    }

    // for psd_grid * cos(outer(t, 2*pi*freq))
    double* cos_outer = new double[n * nfreq];   
    double* sin_outer = new double[n * nfreq];  
    double* Vc = new double[n * nfreq];
    double* Vs = new double[n * nfreq];

    // perform psd_grid * cos(outer(t, 2*pi*freq))
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < nfreq; j++) {
            double angle = 2.0 * M_PI * t[i] * freq[j];
            cos_outer[i * nfreq + j] = psd_grid[i * nfreq + j] * cos(angle);
            sin_outer[i * nfreq + j] = psd_grid[i * nfreq + j] * sin(angle);
        }
    }

    MatrixMult(W, cos_outer, Vc, n, n, nfreq);
    MatrixMult(W, sin_outer, Vs, n, n, nfreq);

    //set up output components
    double* VcT = new double[n * nfreq];
    double* VsT = new double[n * nfreq];

    Transpose(nfreq, n, VcT, Vc);
    Transpose(nfreq, n, VsT, Vs);

    double* A = new double[n*n];
    double* B = new double[n*n];

    MatrixMult(Vc, VcT, A, n, nfreq, n);
    MatrixMult(Vs, VsT, B, n, nfreq, n);

    for(int i=0; i<n; i++){
        for(int j=0; j<n; j++){
            WDM_COV[i*n+j] = A[i*n+j] + B[i*n+j];
        }
    }

    delete[] psd_grid;
    delete[] A;
    delete[] B;
    delete[] VcT;
    delete[] VsT;
    delete[] cos_outer;
    delete[] sin_outer;
    delete[] Vc;
    delete[] Vs;
}

//Uniform Coarse Grained WDM data
void Grained(int chunk_size, int nf, int nt, double* WDM_Covariance, double* grained){
    int new_nt = nt/chunk_size;
    int n = nf*nt;

    for(int f = 0; f<nf; f++){
        int group_dex = 0;

        for(int m = 0; m< new_nt; m++){
            int group_end = group_dex+chunk_size;
            double trace = 0.0;

            for(int l = nt * f + group_dex; l < nt * f + group_end; l++){
                trace += WDM_Covariance[l * n + l];
            }
            double new_chunk = trace/chunk_size;

            grained[f*new_nt+m] = new_chunk;
            group_dex = group_end;
        }
    }
}

//Uniform Coarse Grained WDM Covariance
void Grained_Covariance(double* covariance, int nf, int nt, int chunk_size, double* grained_cov){
    int new_nt = nt/chunk_size;
    int N = nf*nt;
    int n_regions = nf*new_nt;
    
    for(int mu = 0; mu<n_regions; mu++){
        int m_mu = mu/new_nt;
        int blk_mu = mu % new_nt;

        for(int nu = 0; nu<n_regions; nu++){
            int m_nu = nu/new_nt;
            double blk_nu = nu % new_nt;

            double total = 0.0;
            for(int n = blk_mu*chunk_size; n<(blk_mu+1)*chunk_size; n++){
                for(int n_prime = blk_nu*chunk_size; n_prime<(blk_nu+1)*chunk_size; n_prime++){
                    int flatn = m_mu*nt+n;
                    int flatnPrime = m_nu*nt+n_prime;
                    total += covariance[flatn * N + flatnPrime];
                }
            }
            grained_cov[mu * n_regions + nu] = 2*total/(chunk_size*chunk_size);
        }
    }
}

//smallest standard deviation of flatted input data nf rows (the row with the least information)
double Min_STD(int nf, int nt, double* Data){
    double minSTD = 0.0;

    for(int i = 0; i<nf; i++){
        double mean = 0.0;

        for(int j = 0; j<nt; j++){
            mean += Data[i*nt+j];
        }
        mean /= nt;

        double stdtotal = 0.0;
        for(int j = 0; j<nt; j++){
            stdtotal += (Data[i*nt+j]-mean)*(Data[i*nt+j]-mean);
        }
        stdtotal = sqrt(stdtotal/nt);

        if (i == 0 || stdtotal < minSTD) {
            minSTD = stdtotal;
        }
    }
    return minSTD;
}

//non uniformly grained data (ragged array, not easily plottable)
void NU_Grained(int nf, int nt, double* Data, int iterations, double* Out, double tol, int* Regions, int* n_regions){
    //original containers
    double* Grid = new double[nf * nt];
    double* Bin_sizes = new double[nf * nt];
    int* row_len = new int[nf];  

    //grained containers
    double* NUbins = new double[nf * nt];
    double* New_sizes = new double[nf * nt];
    int* new_len = new int[nf];

    //initialize Grid and Bin_sizes:
    for (int f = 0; f < nf; f++) {
        row_len[f] = nt;              // start with every row full length
        for (int j = 0; j < nt; j++) {
            Grid[f * nt + j] = Data[f * nt + j];   // copy the original data to stop too many 0's from entering the chat
            Bin_sizes[f * nt + j] = 1.0;           // start with binwidths of 1 to help count how many members ar in each at the end
        }
    }

    //Do the combining passes
    for(int iter = 1; iter < iterations+1; iter++){

        for(int f = 0; f<nf; f++){
            //point to where the current shape sizes are held
            double* row = &Grid[f*nt];
            double* sizes = &Bin_sizes[f*nt];
            double* out = &NUbins[f*nt];
            double* out_sizes = &New_sizes[f*nt];
            int out_n = 0;
            int index = 0;

            if(iter % 2 == 1){ //if odd do main pairs
                index = 0;
            }else{
                index = 1;
                out[out_n] = row[0];
                out_sizes[out_n] = sizes[0];
                out_n++;
            }
            //weighted averages for combining 
            while(index + 1 < row_len[f]){
                double a = row[index];
                double b = row[index+1];
                double wa = sizes[index];
                double wb = sizes[index+1];

        
                if(fabs(b-a) <= tol){//weighted average if within tolerance
                    out[out_n] = (a*wa + b*wb) / (wa + wb);
                    out_sizes[out_n] = wa+wb;
                    out_n ++;

                }else{//keep them the same
                    out[out_n] = a;
                    out_sizes[out_n] = wa;
                    out_n++;
                    
                    out[out_n] = b;
                    out_sizes[out_n] = wb;
                    out_n++;
                }
                index +=2;
            }
            for(int j = index; j < row_len[f]; j++){ //leftover cells if indexes don't reach the edge
                out[out_n] = row[j];
                out_sizes[out_n] = sizes[j];
                out_n++;
            }
            new_len[f] = out_n;
        }
        //the most annoying way to write: Grid = NUbins; Bin_sizes = New_sizes
        //to reset for the top to start with the new modified dataframe
        for(int f = 0; f < nf; f++){
            row_len[f] = new_len[f];
            for(int j = 0; j < row_len[f]; j++){
                Grid[f * nt + j] = NUbins[f * nt + j];
                Bin_sizes[f * nt + j] = New_sizes[f * nt + j];
            }
        }

    }
    // Final regions output format to be passed to covariance: [freq row, start sample, width]
    int count = 0;
    for(int f = 0; f < nf; f++){
        int start = 0;
        for(int w = 0; w < row_len[f]; w++){
            Regions[count * 3 + 0] = f; //row
            Regions[count * 3 + 1] = start; //start
            Regions[count * 3 + 2] = (int)Bin_sizes[f * nt + w]; //width per region
            count++;
            start += (int)Bin_sizes[f * nt + w];
        }
    }
    *n_regions = count;
    //output ragged grid, if there is no value for that point put a 0 as a placeholder

    for(int f = 0; f < nf; f++){
        for(int j = 0; j < nt; j++){
            if(j < row_len[f]){
                Out[f * nt + j] = Grid[f * nt + j];
            }else{
                Out[f * nt + j] = 0.0;
            }
        }
    }

    delete[] NUbins;
    delete[] New_sizes;
    delete[] new_len;
    delete[] Grid;
    delete[] Bin_sizes;
    delete[] row_len;
}

//non uniformly grained covariance
void NU_Grained_Cov(double* Covariance, int nf, int nt, int* Regions, int n_regions, double* NUgrainedCovariance){
    int N = nf*nt;

    for(int mu = 0; mu<n_regions; mu++){
        int m_mu = Regions[mu * 3 + 0];
        int start_mu = Regions[mu * 3 + 1];
        int w_mu = Regions[mu * 3 + 2];

        for(int nu = 0; nu<n_regions; nu++){
            int m_nu = Regions[nu * 3 + 0];
            int start_nu = Regions[nu * 3 + 1];
            int w_nu = Regions[nu * 3 + 2];


            double total = 0.0;
            for(int n = start_mu; n < start_mu+w_nu; n++){
                for(int nprime = start_nu; nprime < start_nu+w_nu; nprime++){
                    int flatn = m_mu*nt+n;
                    int flatnPrime = m_nu*nt+nprime;
                    total += Covariance[flatn * N + flatnPrime];
                }
            }

         NUgrainedCovariance[mu * n_regions + nu] = 2*total/(w_mu * w_nu);
        }
    }
}


int main(void){
    //all of the variables
    int nf = 10;
    int nt = 30;
    double deltat = 50.0;
    double DeltaT = nf*deltat;
    double DeltaF = 1.0/(2.0*nf*deltat);
    int size = nf*nt;
    int chunk_size = 5;

    //Generate Original Grids
    int n_time = 300;
    double time[n_time];

    //build original time PSD grid
    for (int i = 0; i < n_time; i++) {
        time[i] = 0 + i * 50;
    }

    int nfreq = n_time / 2 + 1;
    double freq[nfreq];
    double dt = time[1] - time[0]; 

    for (int k = 0; k < nfreq; k++) {
        freq[k] = k / (n_time * dt);
    }
    double* grid = new double[n_time*nfreq];
    
    for (int f = 0; f < nfreq; f++) {
        for (int t = 0; t < n_time; t++) {
            grid[f * n_time + t] = S(freq[f], time[t]);
        }
    }

    //Print Smooth WDM S Generator
    for (int f = 0; f < nfreq; f++) {
        for (int t = 0; t < n_time; t++) {
            cout << grid[f * n_time + t];
            if (t < n_time - 1) {
                cout << " ";
            }
        }
        cout << "\n";
    }

    cout << "\n";
    cout << "\n";

    //Generate Discretized Grid

    double* Sgrid = new double[nf*nt];

    for (int i = 0; i < nf; i++) {
        double fi = DeltaF * i;
        for (int j = 0; j < nt; j++) {
            double ti = DeltaT * j;
            Sgrid[i * nt + j] = S(fi, ti);
        }
    }

    //Print Discretized WDM S Generator
    for (int i = 0; i < nf; i++) {
        for (int j = 0; j < nt; j++) {
            cout << Sgrid[i * nt + j];
            if (j < nt - 1) {
                cout << " ";
            }
        }
    cout << "\n";
    }

    cout << "\n";
    cout << "\n";


    //Generate Finite Impulse Response which needs Meyers Window
    double* W = new double[size*size];
    double* wind = new double[nt];

    meyer_window(nf, nt, deltat, wind);
    FIR(nf, nt, deltat, W, wind);
    
    //print the W matrix
    for (int i = 0; i < nf*nt; i++) {
        for (int j = 0; j < nt*nf; j++) {
            cout << W[i * size + j];
            if (j < size - 1) {
                cout << " ";
            }
        }
    cout << "\n";
    }

    cout << "\n";
    cout << "\n";

    //Generate Original Covariance
    double* WDM_COV = new double[size*size];
    WDM_cov(nf, nt, time, W, WDM_COV);

    //print Original Covariance
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            cout << fabs(WDM_COV[i * size + j]);
            if (j < size - 1) {
                cout << " ";
            }
        }
    cout << "\n";
    }

    cout << "\n";
    cout << "\n";


    //Grain WDM Data
    int new_nt = nt/chunk_size;
    double* grainedData = new double[nf*new_nt];
    Grained(chunk_size, nf, nt, WDM_COV, grainedData);

    //print grained Data
    for (int i = 0; i < nf; i++) {
        for (int j = 0; j < new_nt; j++) {
            cout << fabs(grainedData[i * new_nt + j]);
            if (j < new_nt - 1) {
                cout << " ";
            }
        }
    cout << "\n";
    }

    cout << "\n";
    cout << "\n";

    //Grain Covariance
    double* grained_cov = new double[nf*new_nt * nf*new_nt];
    Grained_Covariance(WDM_COV, nf, nt, chunk_size, grained_cov);

    //print grained Covariance
    for (int i = 0; i < nf*new_nt; i++) {
        for (int j = 0; j < new_nt*nf; j++) {
            cout << fabs(grained_cov[i * new_nt*nf + j]);
            if (j < new_nt*nf - 1) {
                cout << " ";
            }
        }
    cout << "\n";
    }

    cout << "\n";
    cout << "\n";

    //NON UNIFORM STUFF~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    //NU grained Data
    int n_regions = 0;
    int* Regions = new int[nf * nt * 3];
    double* NU_out = new double[nf * nt];
    double tol = 5*Min_STD(nf, nt, Sgrid);
    int iterations = 5;

    NU_Grained(nf, nt, Sgrid, iterations, NU_out, tol, Regions, &n_regions);

    //print it?
    for (int f = 0; f < nf; f++) {
        for (int j = 0; j < nt; j++) {
            cout << fabs(NU_out[f * nt + j]);
            if (j < nt - 1) {
                cout << " ";
            }
        }
        cout << "\n";
    }

    cout << "\n";
    cout << "\n";

    //NU grained Covariance
    double* NU_cov = new double[n_regions * n_regions];
    NU_Grained_Cov(WDM_COV, nf, nt, Regions, n_regions, NU_cov);

    //print NU grained cov
    for (int i = 0; i < n_regions; i++) {
        for (int j = 0; j < n_regions; j++) {
            cout << fabs(NU_cov[i * n_regions + j]);
            if (j < n_regions - 1) {
                cout << " ";
            }
        }
        cout << "\n";
    }

    cout << "\n";
    cout << "\n";
    //Delete all of the things:
    
    delete[] grid;
    delete[] Sgrid;
    delete[] wind;
    delete[] W;
    delete[] WDM_COV;
    delete[] grainedData;
    delete[] grained_cov;

}