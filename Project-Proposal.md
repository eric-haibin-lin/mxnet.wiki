# Latency & Memory Optimization of Recurrent Neural Network Training on GPU 

## Summary 
==========================
The project aims at optimizing the recurrent neural network(RNN) training module in [mxnet](https://github.com/dmlc/mxnet) distributed deep learning framework. Specifically, we plan to improve it by efficiently scheduling and parallelizing the learning algorithm on multiple GPU's. 

## Background
==========================
RNN with LSTM cells is widely used in real world applications such as machine translation. Despite its importance, there's little in-depth study on design and implementation of parallel systems which efficiently run the RNN learning algorithm. Mxnet, one of the most popular and promising open source deep learning framework, has an RNN implementation for GPU yet doesn't scale with the number of GPU's available due to naively padding. It also requires users' insight regarding the dataset to configure the system to achieve better training performance. Otherwise, it suffers from great divergence due to workload imbalance and branching caused by variable length sparse matrix input, leading to poor performance during training. 

The goal of this project is to design and implement a scheduler for RNN training which achieves balanced workload assignment on multiple GPU's and exploit the parallelism. One way is to assign inputs of similar training efforts into the same bucket during scheduling and train them simultaneously. One other approach is called 'bunched' training using sentence splicing. It relieves the workload divergence by connecting short sentences into a long one. [Research result](http://mazsola.iit.uni-miskolc.hu/~czap/letoltes/IS14/IS2014/PDF/AUTHOR/IS140373.PDF) has shown that sentence splicing helps achieve around 5 times speed up for RNN training in NLP tasks.

## The Challenge 
==========================
Several Challenges lie in this project:

1.    Implementing training of LSTM includes dealing with various training workload dynamically, which requires a thorough understanding of GPU/CPU/cluster parallel model.
1.    This project is targeted at optimizing training for RNN in mxnet. In that case, we want to find a fast, scalable and platform independent solution.
1.    There might be problems when we try to integrate our solution into the whole mxnet code base.
1.    Although some research works have reported 10x to 27x speedup in some NLP tasks, LSTM network training optimization is still an on-going research field. 

##Resources
=========================
We need multi-GPU compute resource to evaluate the efficiency of our implementation. 

We have contacted and got the advice under one of the founder of mxnet, Mu Li.

## GOALS AND DELIVERABLES. Describe the deliverables or goals of your project.
===============================================
The goals we PLAN TO ACHIEVE in a month:

1.    Run mxnet's non-optimized RNN training on different machines based on its users' everyday uses, e.g. 1, 2, 4 GPU, amazon GPU instance, etc. Get the performance so far.
2.    Write a bucket based static strategy dealing with workload. Get the performance and compare. The code should be accepted by mxnet's administrator.

Extra goals we PLAN TO ACHIEVE

1.    Write a bunch-based dynamic strategy. Get the performance and compare. The code should be accepted by mxnet's administrator.

## Platform Choice 
=============================
The core engine of mxnet is primarily written in C++, and it uses Python to interact with end user to define machine learning policies. We'll implement the module in both languages. 

## Schedule
==============================
* Week 1: project proposal, background study, reviewing existing codebase 
* Week 2: basic performance benchmark 
* Week 3-4: Complete the bucket based approach and get performance compare.
* Week 5-6: Write the bunch based approach and get performance compare.

Some sub-schedules for each week:

Week1:

1. Read the introduction of mxnet (done)
2. Read the bucketing problem of mxnet(done)
3. Clone and install mxnet.( done)
4. Ask Mu for machine to run mxnet. (done)
5. Read 2 papers/articles/blogs on similar problems. (done)
6. Come up with a solution, the most naive one will do. (done)

SCHEDULE. Produce a schedule for your project. Your schedule should have at least one item to do per week. List what you plan to get done each week from now until the parallelism competition in order to meet your project goals. Keep in mind that due to other classes, you'll have more time to work some weeks than others (work that into the schedule). You will need to re-evaluate your progress at the end of each week and update this schedule accordingly. Note the intermediate checkpoint deadline is April 16th. In your schedule we encourage you to be precise as precise as possible. It's often helpful to work backward in time from your deliverables and goals, writing down all the little things you'll need to do (establish the dependencies!).
