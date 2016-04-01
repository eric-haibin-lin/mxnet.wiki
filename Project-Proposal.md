# Performance Optimization of Recurrent Neural Network Training on GPU 

## Summary 
The project aims at optimizing the recurrent neural network(RNN) training algorithm in [mxnet](https://github.com/dmlc/mxnet)<sup>[2]</sup> distributed deep learning framework. Specifically, we plan to improve it by efficiently scheduling and parallelizing the RNN learning algorithm across multiple GPU's. 

## Background
RNN with LSTM cells is widely used in the real world, and proved quite successful on applications such as automatic speech recognition and machine translation<sup>[3][4]</sup>. Despite its importance, there's little in-depth study on design and implementation of parallel systems which efficiently run the RNN learning algorithm. Parallelization of the training algorithms for RNNs are extremely challenging due to its internal training dependencies between every two neighbour time frame. 

Mxnet, one of the most popular and promising open source deep learning framework, has an RNN implementation for GPU, yet doesn't scale with the number of GPU's available, with variable length training inputs. It also requires users' insight regarding the dataset to configure the system to achieve better training performance. Otherwise, it suffers from great divergence due to workload imbalance and branching caused by variable length sparse matrix input, leading to poor performance during training. 

The goal of this project is to design and implement a more efficient RNN training module which achieves balanced workload assignment on multiple GPU's and exploit the parallelism. One way is to assign inputs of similar training efforts into the same bucket during scheduling and train them simultaneously. One other approach is called 'bunched' training using sentence splicing, which relieves the workload divergence by connecting short sentences into a long one. [Research result](http://mazsola.iit.uni-miskolc.hu/~czap/letoltes/IS14/IS2014/PDF/AUTHOR/IS140373.PDF) has shown that sentence splicing helps achieve around 5 times speed up for RNN training in NLP tasks. Further more, a new neural network structure with generalized LSTM-like RNNs<sup>[1]</sup> was proposed to reduce internal dependencies during training to speed up. 

## The Challenge 
Several Challenges lie in this project:

1.    Implementing training of LSTM includes dealing with various training workload dynamically, which requires a thorough understanding of GPU/CPU/cluster parallel model.
1.    This project is targeted at optimizing training for RNN in mxnet. In that case, we want to find a fast, scalable and platform independent solution.
1.    Although some research works have reported 10x to 27x speedup in some NLP tasks, LSTM network training optimization is still an on-going research field. A attempt to reduce inter-dependencies during training requires deep understanding of RNN to make substantial changes in network topology.
1.    The project aims to be merged into the mxnet repository as a result. There may be problems during integration of our solution into the mxnet code base.

##Resources
We need multi-GPU compute resource to evaluate the efficiency of our implementation. 

We have contacted and got the advice under one of the founder of mxnet, Mu Li.

## Goals and Deliverables
The goals we plan to achieve:

1.    Run mxnet's non-optimized RNN training on different machines based on its users' everyday uses, e.g. 1, 2, 4 GPU, amazon GPU instance, etc. Get the performance so far.
2.    Write a bucket based static strategy dealing with workload. Get the performance and compare. The code should be accepted by mxnet's administrator.

Extra goals we plan to achieve

1.    Write a bunch-based dynamic strategy. Get the performance and compare. The code should be accepted by mxnet's administrator.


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
[1] Hwang, K., & Sung, W. (2015, April). Single stream parallelization of generalized LSTM-like RNNs on a GPU. In Acoustics, Speech and Signal Processing (ICASSP), _2015 IEEE International Conference_ on (pp. 1047-1051). IEEE.

[2] Chen, T., Li, M., Li, Y., Lin, M., Wang, N., Wang, M., ... & Zhang, Z. (2015). MXNet: A Flexible and Efficient Machine Learning Library for Heterogeneous Distributed Systems. _arXiv preprint arXiv_:1512.01274.

[3] Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. arXiv preprint _arXiv:1301.3781._

[4] Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. _Neural computation_, 12(10), 2451-2471.