# Transpose 2D

In this project, we try to implement a parallel version of a 2d-matrix-transpose algorithm with OpenMP and TBB.\
We want to create two implementations:

* a memory-bound implementation where we want to hit peak memory performance
* a computational bound artificial implementation where we generate input values instead of loading them from memory

A 2d matrix transposition changes the rows and columns of an arbitrary matrix.
The primary computation consists of the calculation of the output element position.

In the following, we list implementations we made starting with a primitive serial implementation as a baseline.

## Frameworks

### OpenMP API

One of our used frameworks for parallelization is OpenMP. It is a compiler based approach which relies on preprocessor directives to identify parallel code sections. OpenMP is based on a fork-join model to create parallel threads and uses work sharing to distribute parallel work. Also nested parallelism is supported however it is important to be aware of the total number of spawned threads to avoid oversubscription of the system.

### TBB API

TBB is and software library initially developed by Intel which provides parallel constructs without relying on special languages or compilers. This also means that code written with TBB can be easily ported to many processors and operating systems. In contrast to OpenMP TBB uses work-stealing as a load balancing concept. Also nested parallelism is supported.
The problem of oversubscription is highly reduced with TBBs task concept. Instead of actual threads TBB allows the programmer to specify logical parallelism which TBB maps internally to a certain number of threads.

## Problem analysis

In matrix transpose the actual computations a computing device has to perform are only a few arithmetic calculations to determine the position of an output element. Hence the
computational intensity of our problem is extremely low. In this regard the problem is
clearly memory bound and to yield a good performance in a parallelization approach considering memory optimizations is most promising.

In our approaches we always use an input and an output matrix and don't consider in this context an in-place transposition.
Our matrices store the values in a row-major pattern which means each row is consecutively stored after each other in a one-dimensional array.
An example can be seen in the following picture.

<p align="center">
    <img src="pics/row-major.png" alt="drawing" width="200" title="row-major pattern"/>
    <!-- https://en.wikipedia.org/wiki/Row-_and_column-major_order -->
</p>

This means in an matrix transposition accessing consecutive elements in a row of the input matrix results in a strode memory access in the output matrix. Thus we can only read or write in one of the matrices in a coalescing pattern. In the other one the strode access will lead to an expensive memory access. Therefore the biggest performance improvements can be expected from optimizing the access pattern and cache locality. The default access pattern can be seen in the following picture which shows the elements loaded with cache lines in the green boxes. When advancing to the next row of the a matrix the preloaded elements from matrix b can be used. This behavior can only be observed for small matrix dimensions. If too many cache lines have to be loaded for one row the first elements get evicted and no reuse of the data is possible.

<p align="center">
    <img src="pics/long_tiles.jpg" alt="drawing" width="600" title="row-major pattern"/>
    <!-- https://link.springer.com/chapter/10.1007/978-1-4842-4398-5_16 -->
</p>

A widely used approach to increase cache locality is the concept of tiling (also called loop blocking).
During tiling the matrix is subdivided into smaller blocks (so called tiles) which are
individually processed one after each other. Inside of each block each row is still
separated in memory and switching among rows still results in a strode access. However
with tiling the neighboring elements in a row can be reused from the same cache line
because it stays in cache if the dimensions of a tile are chosen appropriately.
The tile size must be chosen according to the actual cache size. Only then no cache line gets evicted during a single block execution.
This optimized access pattern which uses tiles is shown in the following picture.

<p align="center">
    <img src="pics/square_tiles.jpg" alt="drawing" width="600" title="row-major pattern"/>
    <!-- https://link.springer.com/chapter/10.1007/978-1-4842-4398-5_16 -->
</p>

In a cache aware implementation the tile size has to be determined by running multiple test on a specific hardware setup depending on the actual cache size. This limits the
portability of the algorithm.

However in our case also a generic cache-oblivious implementation is possible which determines the tile size automatically. In the present case our matrix is recursively subdivided into smaller tiles until they fit in cache.
A more detailed explanation of our cache-oblivious implementation is given in the TBB section.


## Formal Criteria

In order to fulfill the requirements of the exercise and to have a similar functionality like
the STL-Algorithms we use iterators as our function arguments. Also as we implement general patterns, we stick to a template function so they work generically.

## Serial Implementation

To have a baseline that is at least somehow based on an STL-Algorithm we use the ```for_each()``` function. 
```cpp
template <class Iter1, class Iter2, class OutIter>
void stl_like(Iter1 startIter, Iter2 endIter, OutIter outStart, size_t width){
    int i = 0;
    size_t height = std::distance(startIter, endIter) / width;
    std::for_each(startIter, endIter, [&](ElemntType const &point){
        *outStart = point;     
        i++;
        if(!(i % width))
        {
            std::advance(outStart, -(width-1)*height);  // jump back into first row
            ++outStart;                                 // incrase column by 1
        }
        else
        {
            std::advance(outStart, height);
        }
    });
}
```

In this implementation we go through every row in the input matrix and write the values column-wise in the output matrix. This pattern results in a coalescing read
and a strided write access to memory.

As an alternative we switched this behavior around to get a coalescing write access.

## 

## TBB 

Our basic TBB implementation can be seen in the following code snipped.
```cpp
template <class inIter, class outIter1, class outIter2, class partitioner>
void tbb(inIter inStart, outIter1 startIter, outIter2 endIter, size_t in_rows, size_t gs, partitioner& part){
    const int n_elem = std::distance(startIter, endIter); 
    const size_t in_columns = n_elem / in_rows;
    
    tbb::parallel_for(tbb::blocked_range2d<size_t>(0, in_rows, gs, 0, in_columns, gs), [&](tbb::blocked_range2d<size_t> r){
        // transpose subblock of range2d
        for(size_t x = r.cols().begin(); x < r.cols().end(); ++x){
            for(size_t y = r.rows().begin(); y < r.rows().end(); ++y){
                *(startIter + (x * in_rows + y)) = *(inStart + (y * in_columns + x));
            }
        }
    },part
    );
}
```
The ```parallel_for()``` function receives a ```blocked_range2d``` object according to the actual matrix dimensions. This object then gets internally subdivided depending on the chosen scheduling policy. In our case we use the ```simple_partitioner``` for our cache-oblivious solution to divide the matrix in blocks of the specified grain size. However the grainsize is only a lower bound thus the actual size of the subblocks varies in order to fully divide arbitrary matricies.
Then we iterate over the rows and columns of these tiles and store the input-values in the corresponding output position. 



To achieve the cache-oblivious behavior we use the ```simple_partitioner``` with the ```blocked_range2d``` object.
The range object describes the indices of our input matrix and gets recursively split by the ```simple_partitioner``` along the bigger dimension until the defined grainsize is reached.
Although we previously mentioned that the cache-oblivious algorithm automatically finds an optimal tile size we have to specify a termination condition which definitely
fits into the first level cache.

<p align="center">
    <img src="pics/2d_range_split.jpg" alt="drawing" width="700" title="row-major pattern"/>
    <!-- https://link.springer.com/chapter/10.1007/978-1-4842-4398-5_16 -->
</p>

The internal work stealing behavior of the tbb scheduler leads to a tile execution similar to the pattern shown in the following picture. This traversal pattern leads generically to good data access pattern because even if the tile size dimension is smaller than a cache line the data is reused in one of the following tiles.

<p align="center">
    <img src="pics/traversal_pattern.jpg" alt="drawing" width="500" title="row-major pattern"/>
    <!-- https://link.springer.com/chapter/10.1007/978-1-4842-4398-5_16 -->
</p>

### TBB SIMD

An optimization to the preveiously descriped cache-oblivious version can be achieved by using SIMD istructions for the transposition of the submatricies in every tile.
In a first approach we used OpenMPs ```#pragma omp simd``` directive. However this didn't change anything in the execution time. After several variations of the additional clauses like ```simdlen()``` we continued by using true vector intrinsics.
As both of our machines support 256bit wide vector registers we decided to use the AVX-Intrinsics which allows us to transpose 8x8 blocks in a single subroutine. With this implementation we create additional tiling in each submatrix which results in even smaller blocks that fit in higher cache levels.
Additionaly we highly reduce instruction overhead as we transpose an 8x8 block in one loop iteration. Hence we have an effect similar to loop unrolling.

In this implementation we statically divide the submatricies in 8x8 blocks which might lead to
a border region that cannot be transposed as a full 8x8 block. Therefore we have to manually check if these regions exist an if so transpose these elements one by one like in the version wihtout the vector intrinsics.

In the follwoing we have a code snipped of the function that transposes a 8x8 block with AVX vector intrinsics taken from https://stackoverflow.com/questions/25622745/transpose-an-8x8-float-using-avx-avx2.

```cpp
void tran(float* mat, float* matT, size_t in_w, size_t out_w) {
  __m256  r0, r1, r2, r3, r4, r5, r6, r7;
  __m256  t0, t1, t2, t3, t4, t5, t6, t7;

  r0 = _mm256_load_ps(&mat[0*in_w]);                     //  1  2  3  4  5  6  7  8 
  r1 = _mm256_load_ps(&mat[1*in_w]);                     //  9 10 11 12 13 14 15 16 
  r2 = _mm256_load_ps(&mat[2*in_w]);                     // 17 18 19 20 21 22 23 24 
  r3 = _mm256_load_ps(&mat[3*in_w]);                     // 25 26 27 28 29 30 31 32 
  r4 = _mm256_load_ps(&mat[4*in_w]);                     // 33 34 35 36 37 38 39 40 
  r5 = _mm256_load_ps(&mat[5*in_w]);                     // 41 42 43 44 45 46 47 48 
  r6 = _mm256_load_ps(&mat[6*in_w]);                     // 49 50 51 52 53 54 55 56 
  r7 = _mm256_load_ps(&mat[7*in_w]);                     // 57 58 59 60 61 62 63 64 


  t0 = _mm256_unpacklo_ps(r0, r1);                       //  1  9  2 10  5 13  6 14 
  t1 = _mm256_unpackhi_ps(r0, r1);                       //  3 11  4 12  7 15  8 16 
  t2 = _mm256_unpacklo_ps(r2, r3);                       // 17 25 18 26 21 29 22 30 
  t3 = _mm256_unpackhi_ps(r2, r3);                       // 19 27 20 28 23 31 24 32 
  t4 = _mm256_unpacklo_ps(r4, r5);                       // 33 41 34 42 37 45 38 46 
  t5 = _mm256_unpackhi_ps(r4, r5);                       // 35 43 36 44 39 47 40 48 
  t6 = _mm256_unpacklo_ps(r6, r7);                       // 49 57 50 58 53 61 54 62 
  t7 = _mm256_unpackhi_ps(r6, r7);                       // 51 59 52 60 55 63 56 64 


  r0 = _mm256_shuffle_ps(t0,t2,_MM_SHUFFLE(1,0,1,0));    //  1  9 17 25  5 13 21 29 
  r1 = _mm256_shuffle_ps(t0,t2,_MM_SHUFFLE(3,2,3,2));    //  2 10 18 26  6 14 22 30
  r2 = _mm256_shuffle_ps(t1,t3,_MM_SHUFFLE(1,0,1,0));    //  3 11 19 27  7 15 23 31 
  r3 = _mm256_shuffle_ps(t1,t3,_MM_SHUFFLE(3,2,3,2));    //  4 12 20 28  8 16 24 32 
  r4 = _mm256_shuffle_ps(t4,t6,_MM_SHUFFLE(1,0,1,0));    // 33 41 49 57 37 45 53 61 
  r5 = _mm256_shuffle_ps(t4,t6,_MM_SHUFFLE(3,2,3,2));    // 34 42 50 58 38 46 54 62 
  r6 = _mm256_shuffle_ps(t5,t7,_MM_SHUFFLE(1,0,1,0));    // 35 43 51 59 39 47 55 63 
  r7 = _mm256_shuffle_ps(t5,t7,_MM_SHUFFLE(3,2,3,2));    // 36 44 52 60 40 48 56 64 


  t0 = _mm256_permute2f128_ps(r0, r4, 0x20);             //  1  9 17 25 33 41 49 57
  t1 = _mm256_permute2f128_ps(r1, r5, 0x20);             //  2 10 18 26 34 42 50 58 
  t2 = _mm256_permute2f128_ps(r2, r6, 0x20);             //  3 11 19 27 35 43 51 59
  t3 = _mm256_permute2f128_ps(r3, r7, 0x20);             //  4 12 20 28 36 44 52 60 
  t4 = _mm256_permute2f128_ps(r0, r4, 0x31);             //  5 13 21 29 37 45 53 61 
  t5 = _mm256_permute2f128_ps(r1, r5, 0x31);             //  6 14 22 30 38 46 54 62 
  t6 = _mm256_permute2f128_ps(r2, r6, 0x31);             //  7 15 23 31 39 47 55 63 
  t7 = _mm256_permute2f128_ps(r3, r7, 0x31);             //  8 16 24 32 40 48 56 64 

  _mm256_store_ps(&matT[0*out_w], t0);
  _mm256_store_ps(&matT[1*out_w], t1);
  _mm256_store_ps(&matT[2*out_w], t2);
  _mm256_store_ps(&matT[3*out_w], t3);
  _mm256_store_ps(&matT[4*out_w], t4);
  _mm256_store_ps(&matT[5*out_w], t5);
  _mm256_store_ps(&matT[6*out_w], t6);
  _mm256_store_ps(&matT[7*out_w], t7);
}
```
In the first instruction block we load the 8x8 block in the vector registers with a 256bit load instruction for each single row.
Then we have to unpack these values and split them into new registers for the shuffle instruction.
The shuffle instruction takes two registers as input and picks elements symmetrically from the two input vectors. In that sense it's a specialization of a gather instruction. The control word consists of
two gather positions form the first input vector and two for the second input vector. The 4-value gather operation is performed on the upper half of the input and the output registers and also on the lower
half of the input and output vectors.

After that we have to rearrange the values of the upper and lower half registers with the `_mm256_permute2f128_ps`
instructions to achieve the last step of the transposition. The instruction again takes two input registers and a control word that specifies the gather positions. The instruction selects a 128bit chunk respectively 4 float values from the given position in the control word and stores them in the output register.



### NUMA Aware Data Placement

Even though the cache-oblivious implementation can be used on different machines with different cache sizes it doesn't allow a NUMA aware data placement. As we rely on the ```simple_partitioner``` to divide the matrix into subblocks of the specified grain size we cannot
determine which thread accesses which data because of the work-stealing scheduling policy of TBB.

The ```static_partitioner``` would allow a deterministic data access for every thread and hence would allow a NUMA aware data placement but then our subblocks won't fit in cache anymore as the chunk size for each thread is as big as possible. Also the traversal pattern is lost with this scheduling policy.

The use of the ```affinity_partitioner``` is also impractical as we lose knowledge of the chunk size at all. The specified grain size is only a lower bound and thus we cannot guarantee that each submatrix actually fits in cache.



## OpenMP

As a first approach with OpenMP we start with a naive implementation. We iterate over the rows and columns of the matrices in two nested for loops and parallelize one of the loops with the
```#pragma omp parallel for``` directive. To create a coalescing write access in the output matrix we step through the input matrix column by column in the inner loop. We only parallelize
the outer loop because otherwise the individual work for one thread is to small compared to the
forking overhead.


```cpp
template <class inIter, class outIter1, class outIter2>
void openMP(inIter inStart, outIter1 startIter, outIter2 endIter, const size_t in_rows){
    const int n_elem = std::distance(startIter, endIter); 
    const size_t in_columns = n_elem / in_rows;

    #pragma omp parallel for schedule(static)
    for(size_t x = 0; x < in_columns; x++){
        for(size_t y = 0; y < in_rows; y++){
            *(startIter + (x * in_rows + y)) = *(inStart + (y * in_columns + x));
        }
    }
}
```

As we described in the problem analysis we want to leverage data locality to increase performance.
Hence we want to introduce tiling in our OpenMP version as well. However as OpenMP doesn't provide
a mechanism to automatically subdivide the problem we create tiles manually and therefore implement a cache-aware solution.

### OpenMP Tiled

To to introduce tiling in our OpenMP version, we add two additional loops in our code.
In the outer two loops we iterate over the blocks in both dimensions and in the inner two loops we iterate over the rows and columns of the submatrices like in the naive version.
In this case he have to determine the block size experimentally for every machine as we have to trim this parameter for the individual cache sizes.

The following code snippet shows the algorithm for the regular blocks.

```cpp
template <class inIter, class outIter1, class outIter2>
void openMPTiled(inIter inStart, outIter1 startIter, outIter2 endIter, const size_t in_rows, const size_t blocksize){
    const int n_elem = std::distance(startIter, endIter); 
    const size_t in_columns = n_elem / in_rows;
    
    #pragma omp parallel for schedule(static)
    for (int i = blocksize; i <= in_columns; i += blocksize) {                   
        for (int j = blocksize; j <= in_rows; j += blocksize) {           
            for (int k = i - blocksize; k < i; ++k) {
                for (int l = j - blocksize; l < j; ++l) { 
                    *(startIter + (l + k * in_rows)) = *(inStart + (k + l * in_columns));
                }
            }
        }
    }
}
```
Because of the static block size we have the same problem like in the TBB SIMD version.
Here we also have to check if the matrix is completely transposable with the given block size.
Else we have to take care of the border regions and transpose the remaining elements individually.

Another thing that comes to mind is parallelizing additional loops in this implementation as we have doubled the number of for loops. It is possible to collapse the two outermost for-loops and schedule blocks to each thread. If this yields better performance has to be tested. Further parallelization however is not feasible as we would break up our tiles and thus would loose the
desired locality.

### OpenMP Tiled SIMD

Also in our OpenMP version, we consider vectorization to be beneficial and therefor want to use SIMD instructions. However just like in the TBB version the use of the ```#pragma omp simd``` directive doesn't change much in performance hence we use the AVX Intrinsics again in the same manner like in the TBB version.

The following code snipped shows the transposition algorithm for the regular blocks.

```cpp
template <ssize_t simd_width, class inIter, class outIter1, class outIter2>
void openMPIntrin(inIter inStart, outIter1 startIter, outIter2 endIter, const size_t in_rows, const size_t blocksize){
    //blocksize can only be a multiple of 8
    const int n_elem = std::distance(startIter, endIter); 
    const size_t in_columns = n_elem / in_rows;
    
    #pragma omp parallel for schedule(static)
    for (int i = blocksize; i <= in_columns; i += blocksize) { 
        for (int j = blocksize; j <= in_rows; j += blocksize) {
            for (size_t k = i - blocksize; k < i; k += 8) {
                for (size_t l = j - blocksize; l < j; l += 8) {
                    tran(&(*(inStart + (k + l * in_columns))), &(*(startIter + (l + k * in_rows))), in_columns, in_rows);
                }
                
            }           
        }
    }
}
```

Because of the static size of the SIMD blocks it could happen that the tile cannot be completely transposed by 8x8 blocks. For simplification we just allow block sizes which are multiples of 8.


### NUMA Aware Data Placement

By using the static scheduling policiy of OpenMP we have a deterministic assignment of threads to data elements and can therefore implement a NUMA aware data placement. With regard to the first touch policy we initialize the data in the same order in which we execute the transposition. This means the loop structure as well as individual start and end values during the initialization correspond to the loops in the examples.

Furthermore, we use a custom allocator to put the initial data into the NUMA-regions of the actual thread that writes the data for the first time.


## Results

In the following section, we want to visualize and interpret our benchmark results.
We distinguish between memory and computational performance on our two
test systems.

<u>//TODO describe test machines</u>

### Memory Benchmarks

Before we look at actual results we want to have a look at the necessary data movements for our transposition.

For the out of place transposition we have to load the input matrix
and store the output matrix.
This results in 2 * matrix_width * matrix_heigth * sizeof(float) moved
bytes.
As we just reorder the input elements and store the exact same number of elements in the output matrix our algorithm behaves close to a copy instruction. Therefore we use the copy-benchmark of the likwid benchmarking application to measure the maximum achievable memory bandwidth for each of our two test systems.
The results of the benchmark can be seen in the following table.


| likwid benchmark  |     Media     |  Rome |
|----------|:-------------:|------:|
| copy |  18.2 GB/s | 98.9 GB/s |

These results correspond to our own measured copy performance.
Since the memory benchmark uses a perfectly aligned memory access pattern
we expect a lower memory performance in the transposition algorithm.
However, the copy benchmark serves as a roofline for our implementation.

Test Setting:\
For the following memory benchmarks we always use square matrices starting from a matrix width
of 2<sup>5</sup> upto a width of 2<sup>15</sup> with single precision floating point values as elements.
The Media Node has UMA Architecture and features an Intel(R) Xeon(R) CPU E3-1585 v5 with 4 physical and 8 logical cores.
It has 32KB L1 cache, 256KB L2 cache and a shared L3 cache with 8MB.\
We also include the size of the cache levels in the following plots by drawing vertical lines
at total cache size / sizeof(float). It must be noted that it's unlikely due to cache conflicts that the whole cache size can always be used.

### Basic Versions

In the following we present our results of the simple OpenMP and TBB implementation.
To have a comparison we also include the achieved performance of the serial version.
We first look at the results of the Media Node as we want to describe only algorithmic
optimizations without the influence of NUMA effects. Those will be introduced later on the Rome Node.

In the performace plot we measured the achieved bandwidth over an increasing problem size. For OpenMP we used static scheduling and for TBB the simple partitioner with a grain size of 64.

<p align="center">
    <img src="pics/Basic_media.jpg" alt="drawing" width="500" title="Basic media plot"/>
</p>

As expected we can see that the serial implementation clearly performs worse than all other parallel solutions. The vertical lines for L1 and L2 are calculated considering the caches of every core so only the L3 line is applicable for the serial version.
The performance of the serial implementation drops after the problem no longer fits into L3.
We assume that L1 and L2 have little impact on the performance because of little to no spatial locality in our naive implementation.
The OpenMP version clearly sees a performance improvement over the serial version. Especially when the problem fits into cache. However the moment the problem size exceeds the last level cache the performance significantly drops and it performs only slightly better than the serial implementation. In this version we increased the used cores but we still don't create locality in our code. 

In contrast the tbb version performs much better than the OpenMP version also when exceeding the cache size. As described in the [TBB](#tbb) section the TBB version uses an cache oblivious approach to use locality independent of the actual cache size of the architecture.
Therefore the drop after L3 is not that big compared to the other versions.

In all our implementations we read the elements of the input matrix with a stride to have
a contiguous write access for the output matrix. Here we included a version of TBB that switches the memory access pattern around so the contiguous memory access is in the input matrix. But it can be seen that this version performs worse than with a contiguous write access. Therefore we stick to contiguous write pattern in all other implementations.


### Tiled Versions

Like we described in the [OpenMP Tiled](#openmp-tiled) section we want to reuse elements that are already fetched with a cache line to maximize bandwidth performance.
In the following plot we can see the results of this version.

We used a tile width of 64 elements similar to the defined grain size of the blockedrange2d used in the TBB version. We still use the static scheduling of OpenMP and have included the TBB version from the last plot for comparison.

<p align="center">
    <img src="pics/Tiled_media.jpg" alt="drawing" width="500" title="Tiled Media"/>
</p>

We can see that the OpenMP Tiled version achieves a similar performance to the TBB version.
So the changes introduced are having the desired effect. The cache oblivious TBB solution still performs slightly better than the OpenMP version with a static tiling. We explain this with
the traversal pattern of the cache oblivious algorithms which allows data reuse even at the transition of adjacent tiles (see [TBB](#tbb)). In both algorithms we are already close to peak performance. With the 14.2 GB/s for TBB and 13.2 GB/s for OpenMP Tiled we reach around 75% of the peak performance.

In addition to the TBB version and the OpenMP tiled version we also included a SIMD version for each
of the algorithms. In these we used the `#pragma omp simd` directive to vectorize the
inner loop. Unfortunately it seems like the compiler doesn't use the vector registers as the 
performance almost stays the same.

### Intrinsic Versions

Because the use of OpenMPs' SIMD directive yields no additional performance we implemented versions for OpenMP and TBB as described in [TBB SIMD](#tbb-simd) by using actual AVX-intrinsics.

By using the Intrinsics we found a tile width respectively a grainsize of 128 elements to be optimal. An analysis regarding these parameters can be found in the following section.
As a reminder we still use square matrices with the static scheduling policy in OpenMP and the
```simple_partitioner``` in TBB.

The following plot shows the memory performance of the intrinsics implementations.
For comparison we included the tiled versions without the AVX-intrinsics.

<p align="center">
    <img src="pics/AVX_media.jpg" alt="drawing" width="500" title="Tiled Media"/>
</p>

We can see that we can achieve a significant performance increase as long as the problem fits into L3 but there is also a small increase in the sustained bandwidth after the problem no longer fits into cache compared to the versions without vectorization.
Also in the vectorized implementations the TBB performs slightly better than OpenMP.
Again we assume that this is related to the cache-oblivious behavior.

With our last optimization we achieved a sustained bandwidth of 15.8 GB/s with TBB what translates to 87% peak performance. And in the case of OpenMP we reach 14.6 GB/s and respectively 80% peak performance.


### Tile Size Analysis

The presented solutions in the previous sections used different tile sizes for an optimal performance. We determined these experimentally and want to share our measured results 
in the following plot.

<p align="center">
    <img src="pics/blockcomp3_media.jpg" alt="drawing" width="500" title="Tiled Media"/>
</p>

In this scenario we no longer vary the problem size but chose a fixed matrix size of 2<sup>14</sup> x 2<sup>14</sup> elements to measure the sustained bandwidth.
Instead of the number of transposed elements the horizontal axis now shows the tile width respectively the grainsize. The shape of a tile is still quadratic.

It can be seen that non vectorized versions of OpenMP and TBB are very sensitive with regards to the chosen tile size. The curve of OpenMP tiled drops very fast to a minimal performance when
exceeding a tile size of 128. The cache oblivious TBB version has a similar behavior but it has
a plateau between a tile size of 130 and 240 during which it can maintain a mediocre performance
before it further drops to its minimum. By increasing the minimum tile size of the cache-oblivious algorithm we limit its self adapting behavior so it can no longer use the full cache hierarchy but has to use bigger and slower cache levels.
For both of these implementations we decided on a rather conservative tile size of 64 to be optimal as it yield almost the best performance and is still quite far away from a tile size where small changes in size cause severe penalties.

When looking at the vectorized implementations there are also drops in performance but these are much smaller than the ones in the non vectorized versions.
The quite consistent bandwidth is not a result of using vector instructions in general but of the associated memory access pattern. Because our vectorized function transposes blocks of 8x8 elements we actually introduced a second layer of tiling as we move with the 8x8 subtiles across the original tiles. Thus the bandwidth stays quite high even after exceeding a tile size of 128.

What was still surprising for us was the extremely consistent performance of the vectorized TBB algorithm. It seems like the combination of the cache-oblivious algorithm with the second layer of tiling by the vector instructions creates a very robust algorithm which is almost independent of the minimum tile size.
For our vectorized versions we chose a tile size of 128 to be optimal.


### Scheduling policies

## ROME
Test Setting:\
In the next test case we keep the input data set identical. We still perform a matrix transposition using square matrices starting from a matrix width
of 2<sup>5</sup> upto a width of 2<sup>15</sup> with single precision floating point values.
We also compare our different implementations against each other but the significant change is
that we use completely different hardware.

We switch from the Media node to the Rome node which has a NUMA architecture and features
an AMD EPYC 7662 processor with 64 physical and 128 logical cores.
It has 32KB L1 cache and 512KB L2 cache for each core and also 16 x 16MB L3 cache.

Due to the high core count the CPU can leverage much more concurrency for performance however the
NUMA architecture is an additional component to consider in possible optimizations.
To get close to the new peak memory performance of 98.9 GB/s NUMA aware data placement might be essential.

Our first approach was to simply try the configuration we used for our best results on the media node. The achieved performance can be seen in the following plot.

<p align="center">
    <img src="pics/MemRome_NoNumaDynSimple_rome.jpg" alt="drawing" width="500" title="Tiled Media"/>
</p>

We kept the dynamic scheduling of OpenMP, the simple_partitioner for TBB as well as the tile_width of 128 for both of our AVX implementations and 64 for the other tiled versions.
But as we can see the results are far from the peak performance.
We get these bad results because we don't initialize our data with respect to the NUMA architecture but this is one of the major differences between the two machines and has to be
considered.
Currently our data is initialized by a single thread and resides only in a single NUMA node.
Therefore we observe high access latencies when a thread from another NUMA region accesses the data.

### ROME NUMA Aware
As we could see an implementation without NUMA-aware data placement results in bad performance so our fist optimization on ROME tackles exactly this problem.
Now we initialize our data with multiple threads and in the exact same pattern as we execute
the transposition later on. With regards to the first touch-policy we want to initialize the
data in the NUMA-node where we process the data afterwards.
Additionally we introduce the use of the OpenMP Places environment variables that allow us the pinning of threads to physical cores.
We got the best results by using ```OMP_PLACES=cores``` with ```OMP_PROC_BIND=true```
and for OpenMP we switch from dynamic scheduling to a static scheduling to get a static
work assignment to threads.
For TBB we can achieve the same behavior with the static partitioner but this has the disadvantage of loosing control over the actual tile width as TBB uses the specified grainsize only as a lower bound when using the static partitioner. This leads to
bad performance as we loose the improved cache usage of our tiling approach because
the tiles don't fit into cache anymore (see [TBB](#tbb)).

Hence we have to stick to the simple partitioner to keep control over the minimum tile width in our cache-oblivious solution. 
The only optimization we do for TBB is that we initialize our data also in parallel and in
the same pattern like we process the data later on so its spread across all NUMA-nodes.
However with TBBs work stealing
scheduling we cannot guarantee that the same thread that initialized the data also
processes the data but still this optimization increases performance significantly.

A performance plot when using the static_partitioner can be seen in appendix XY !!!!!!!!! Instert APPENDIX!!!!!!!!!!!!


The results when using the simple partitioner and static scheduling for OpenMP together 
with OpenMP Places and a tile width of 64 can be seen in the following picture.

<p align="center">
    <img src="pics/ROME_size_static_simple_cores_true.jpg" alt="drawing" width="500" title="Tiled Media"/>
</p>

We can see that the performance for the AVX versions improves a  lot compared to the non-NUMA-aware version but all the other implementations are still far from peak performance.
We attribute the gain in performance for our AVX versions to the additional level of tiling as we are always transposing an 8 x 8 block in our vector registers.

We assume that adjusting the tile width for the other versions without the additional layer of tiling could also improve performance.

### ROME Tile Width Adjustment

For the analysis of an optimal tile width on the Rome machine we again keep the problem size constant at 2<sup>15</sup> x 2<sup>15</sup> and steadily increase the tile width.
For all the other parameters we stick to the NUMA-aware configuration from the last plot.

<p align="center">
    <img src="pics/ROME_block_static_simple_cores_true.jpg" alt="drawing" width="600" title="Tiled Media"/>
</p>

For the AVX versions with the additional layer of tiling we see similar results to the media machine. Varying the tile width for the bigger tile has a smaller impact on performance compared to implementations with only a single layer of tiling.

What is significant for theses versions is that it seems like a very small tile width of
8 results in by far the best performance.
So just like we assumed in our previous plot we have chosen the wrong tile width.
For the single layer tiling implementations very small tiles are beneficial for both
TBB and OpenMP.


<p align="center">
    <img src="pics/ROME_size_static_simple_cores_true_gs8.jpg" alt="drawing" width="600" title="Tiled Media"/>
</p>

Notes: Serial raus machen und am anfang einmal mit STL zeigen?

### TBB Task Arena



