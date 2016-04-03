# Performance Optimization of Recurrent Neural Network Training on GPU 

## Summary 
The project aims at optimizing the recurrent neural network(RNN) training algorithm in [mxnet](https://github.com/dmlc/mxnet)<sup>[2]</sup> distributed deep learning framework. Specifically, we plan to improve it by efficiently scheduling and parallelizing the RNN learning algorithm across multiple GPU's. 

## Background
RNN with LSTM cells is widely used in the real world, and proved quite successful on applications such as automatic speech recognition and machine translation<sup>[3][4]</sup>. Despite its importance, there's little in-depth study on design and implementation of parallel systems which efficiently run the RNN learning algorithm. Parallelization of the training algorithms for RNNs are extremely challenging due to its internal training dependencies between every two neighbour time frame. 

Mxnet, one of the most popular and promising open source deep learning framework, has an RNN implementation for GPU, yet doesn't scale with the number of GPU's available, with variable length training inputs. It also requires users' insight regarding the dataset to configure the system to achieve better training performance. Otherwise, it suffers from great divergence due to workload imbalance and branching caused by variable length sparse matrix input, leading to poor performance during training. 

For example, LSTM-RNN model can be trained to predict the next word in a sentence. Suppose we have 2 training inputs as follows: 
> 1. Although preliminary findings were reported more than a year ago the latest results appear in today's new England journal of medicine a forum likely to bring new attention to the problem.

> 2. There is no asbestos in our products now.

Notice that they differ significantly in length, and the RNN for longer sentence is unrolled **31** times while the one for shorter sentence only **8** times during training. This indicates that the longer sentence requires much more computation resource to train. Inputs with variable length bring variable workload. This is particularly terrible when trained with SIMD due to workload imbalance. 

The goal of this project is to design and implement a more efficient RNN training module which achieves balanced workload assignment on multiple GPU's and exploit the parallelism. One way is to assign inputs of similar training efforts into the same bucket during scheduling and train them simultaneously. Another approach is called 'bunched' training using sentence splicing, which relieves the workload divergence by connecting short sentences into a long one. [Research result](http://mazsola.iit.uni-miskolc.hu/~czap/letoltes/IS14/IS2014/PDF/AUTHOR/IS140373.PDF) has shown that sentence splicing helps achieve around 5 times speed up for RNN training in NLP tasks.

The first approach (bucketing) groups training inputs with similar lengths together to achieve better resource utilization for SIMD. For example, given inputs of length `15,16,35,19,34,58,12,56,33,53,40`, we may divide them into 3 buckets: bucket 1 has inputs of length `15,16,19,12`, bucket 2 has inputs of length `35,34,33,40` and bucket 3 has inputs of length `58,56,53`. During training, bucket 1 is fed to a RNN unrolled 20 times, bucket 2 to a RNN unrolled 40 times, and bucket 3 to RNN unrolled 60 times, which is dramatically different from instantiation of RNN models for **each** input. (Sentence with shorter length should be padded in each bucket so that the same RNN instance can be used). In the case for multiple GPU's, we need to assign the buckets to GPU's based on each GPU's workload, which requires a dynamic scheduler to assign tasks to each GPU to avoid workload imbalance among GPU's. This is the approach we mainly focus on for this project. 

The second approach (bunched splice) modified the structure of RNN, where a single large LSTM-RNN can be used to train several small inputs. For example, two inputs 

> 1. Cray computer has applied to trade on nasdaq.
> 2. There is no asbestos in our products now.

can be bunched into a longer representation

> Cray computer has applied to trade on nasdaq ||separator|| There is no asbestos in our products now

to avoid training with small RNN's. The workload of bunched RNN depends on number of separators as well as the length of bunched inputs. This **may** lead to better performance when trained in parallel. 


## The Challenge 
Several challenges lie in this project:

1.    Implementing training of LSTM includes dealing with various training dynamic workload, which requires a thorough understanding of GPU/CPU/cluster parallel model. In the setting of distributed machine learning system, We need to identify and evaluate different implementation in terms of computation and communication during distributed training. The performance also depends on other training parameter such as training batch size. 
1.    This project is targeted at optimizing training for RNN in mxnet. In that case, we want to find a fast, scalable and platform independent solution. (Hence dynamic scheduling is desirable)
1.    Although some research works have reported 10x to 27x speedup in some NLP tasks, LSTM network training optimization is hard and still an on-going research field. 
1.    The bunched approach requires modification of the structure of the RNN as well as the learning algorithm. The implementation may be non-trivial on mxnet. 
1.    The project aims to be merged into the mxnet repository as a result. The code base is very large and complex, and mxnet has its own programming model and dependency engine. Navigating the codebase and integration of our solution into the mxnet code base is not easy. 

##Resources
We need multi-GPU compute resource to evaluate the efficiency of our implementation. 

We have contacted and got the advice under one of the founder of mxnet, Mu Li.

## Goals and Deliverables

The basic goals we plan to achieve:

1.    Run mxnet's non-optimized RNN training on different machines based on its users' everyday uses, e.g. 1, 2, 4 GPU, amazon GPU instance, etc. Get the performance so far.
2.    Write a bucket based strategy dealing with workload. Get the performance and compare. The code should be accepted by mxnet's author.

Extra goals we plan to achieve..

1.    Implement a bunch-based strategy. Get the performance and compare. The code should be accepted by mxnet's author.


## Platform Choice 
The core engine of mxnet is primarily written in C++, and it uses Python to interact with end user to define machine learning policies. We'll implement the module in both languages. 

## Schedule
* Week 1: project proposal, background study, reviewing existing codebase 
* Week 2: basic performance benchmark 
* Week 3-4: Complete the bucket based approach and get performance compare.
* Week 5-6: Write the bunch based approach and get performance compare.

---------------------
Some sub-schedules for each week:

Week1:

1. Read the introduction of mxnet (done)
2. Read the bucketing problem of mxnet(done)
3. Clone and install mxnet.( done)
4. Ask Mu for machine to run mxnet. (done)
5. Read 2 papers/articles/blogs on similar problems. (done)
6. Come up with a solution, the most naive one will do. (done)

## References
[2] Chen, T., Li, M., Li, Y., Lin, M., Wang, N., Wang, M., ... & Zhang, Z. (2015). MXNet: A Flexible and Efficient Machine Learning Library for Heterogeneous Distributed Systems. _arXiv preprint arXiv_:1512.01274.

[3] Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. arXiv preprint _arXiv:1301.3781._

[4] Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. _Neural computation_, 12(10), 2451-2471.