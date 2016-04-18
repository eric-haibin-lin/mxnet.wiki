# What we've achieved so far
----------------------------

In the past 2 weeks, we have implemented a general bucket-based training scheduler for PennTreeBank model based on mxnet framework. With this training scheduler, we have achieved 1.3x speedup on a dataset of approximately 1 million words. Furthermore, our bucket-based approach is designed for general purpose and can be applied to other training task easily. Right now we are actively working with author of mxnet to integrate out approach into mxnet framework. In the coming weeks, if possible, we will test our approach's speed up in a English-German translation task in a distributed training situation.

We have also gone through the model parallel based mxnet framework and plan to write a optimized data loader for it.

## Progress so far
* Week 1: project proposal, background study, reviewing existing codebase (done)
* Week 2: basic performance benchmark (done)
* Week 3-4: Apply the bucket based approach to data parallelism training and benchmark performance (done) 
* <del>Week 5-6: Write the bunch based approach and get performance compare.</del> 
*  **Week 5-6: Apply the bucket based approach to model parallelism and benchmark performance** (changed plan)

# Results
--------------------------
In a word, we achieved everything on the schedule. 

Auto gen with batch size 32 

| Bucket | Batch size | 1 GPU (mins) |  2 GPU (mins) | 3 GPU (mins) | 4 GPU (mins)
| --- | --- | --- | --- | --- | --- | 
| no bucket | 32 | 124 | 132 | 152 | Hang
| 10, 20, 30, 40, 50, 60 | 32 | 45 | 54 | 62 | Hang
| auto gen | 32 | 34 | 45 | 51 | 62 


Auto gen with batch size 128

| Bucket | Batch size | 1 GPU (mins) |  2 GPU (mins) | 3 GPU (mins) | 4 GPU (mins)
| --- | --- | --- | --- | --- | --- | 
| no bucket | 128 | 91 | 58 | 63 | 68
| 10, 20, 30, 40, 50, 60 | 128 | 27 | 21 | 19 | 26 
| auto gen |128 | 20 (1.35x) | 16(1.31x) | 18(1.05x) | 20(1.3x) 


![](https://cloud.githubusercontent.com/assets/5545640/14548692/56003346-0287-11e6-859e-8e15c4f8f458.png)

The figure above shows the speedup of no-bucketing, default-bucketing and auto bucketing in 1 to 4 gpu situations. Our methods gets the highest results.

![](https://cloud.githubusercontent.com/assets/5545640/14548483/2677ce06-0285-11e6-8cfe-24a16465119e.png)

The figure above shows the training time of three methods when using mini-batch of size 32. We can see our method outperform the benchmark. One thing to notice is that when batch size is small, the computation intensity is low. More portion of time is spent on communication between GPUs. Thus, the time goes up with GPU number.

![](https://cloud.githubusercontent.com/assets/5545640/14548485/29a94b90-0285-11e6-8364-b8f814ca043d.png)

The figure above shows the training time of three methods when using mini-batch of size 128. We can see our method outperform the benchmark.


# What is XXX section
-------------------------
After reading the previous 2 sections, you must have not understand lots of it. Because it is just too hard explain what we have done and GPU-based speedup terms within in short paragraph. In this section we will focus on explaining some terms of it.

## What is LSTM
==========================
Christopher Olah has a [great blog post](http://colah.github.io/posts/2015-08-Understanding-LSTMs/) about LSTM with beautiful and clear illustrations. So we will not repeat the definition and explanation of what an LSTM cell is here. 

## What is problem we are attacking
==========================
We are attacking GPU training speedup for Recurrent Neural Network(RNN) model. RNNs are networks with loops in them, allowing information to persist.

![Recurrent Neural Networks have loops.](http://colah.github.io/posts/2015-08-Understanding-LSTMs/img/RNN-rolled.png)

As you can see, the output `h_t` is also the input. Thinking about a sequence of input `x_1,...,x_t`, the model needs to be unrolled.

![An unrolled RNN](http://colah.github.io/posts/2015-08-Understanding-LSTMs/img/RNN-unrolled.png)

The length of sequence of lstm unrolled is the length of input sequence. If we have such input sentence(word sequence):
> 1. Although preliminary findings were reported more than a year ago the latest results appear in today's new England journal of medicine a forum likely to bring new attention to the problem.

> 2. There is no asbestos in our products now.

Then the unrolled lstms for the 2 sentences are of different length. The variance of unrolled sequence does no harm in a single thread sequential scenario. However, in the training process, we cannot train for one sentence after another. In that case, it might be longer than your Ph.D to finish training. Thus, we need to train sentences in parallel.

***Here comes the problem.*** Variance of sentence length means variance of training workload within a mini-batch(usually we train 32-100 data at a time as a mini-batch). However, it is too much a waste of memory and time to unroll several lstm model for a mini-batch. In practice, machine learning framework will pad non-information words at the end of short sentences to make all the sentences the same length.  Clearly, this implementation will results in waste of computation. 

What's more, same problem lies in almost every learning task using lstm model. For example, in machine translation, the training data consists of a pair of sentence of different languages. It requires more insight into the task to allocate training data. Thus, We want to design a general data aligning method that can be computed efficiently. 

## Future work: What is Model Parallelism
==========================