# Latency & Memory Optimization of Recurrent Neural Network Training on GPU 

## Summary 
The project aims at optimizing the recurrent neural network(RNN) training module in [mxnet](https://github.com/dmlc/mxnet) distributed deep learning framework. Specifically, we plan to improve it by efficiently scheduling and parallelizing the learning algorithm on multiple GPU's. 

## Background
RNN with LSTM cells is widely used in real world applications such as machine translation. Despite its importance, there's little in-depth study on design and implementation of parallel systems which efficiently run the RNN learning algorithm. Mxnet, one of the most popular and promising open source deep learning framework, has an RNN implementation for GPU yet doesn't scale with the number of GPU's available. It also requires users' insight regarding the dataset to configure the system to achieve better training performance. Otherwise, it suffers from great divergence due to workload imbalance and branching caused by variable length sparse matrix input, leading to poor performance during training. 

The goal of this project is to design and implement a scheduler for RNN training which achieves balanced workload assignment on multiple GPU's and exploit the parallelism. One way is to assign inputs of similar training efforts into the same bucket during scheduling and train them simultaneously. 

## The Challenge 
As mentioned before, there's little study on implementation of efficient computation for RNN learning algorithms across GPU's. The field is not well-explored and there's no well-defined solution to this problem. 



THE CHALLENGE. Describe why the problem is challenging. What aspects of the problem might make it difficult to parallelize? In other words, what to you hope to learn by doing the project?

Describe the workload: what are the dependencies, what are its memory access characteristics? (is there locality? is there a high communication to computation ratio?), is there divergent execution?
Describe constraints: What are the properties of the system that make mapping the workload to it challenging?

##Resources

We need multi-GPU compute resource to evaluate the efficiency of our implementation. 

RESOURCES. Describe the resources (type of computers, starter code, etc.) you will use. What code base will you start from? Are you starting from scratch or using an existing piece of code? Is there a book or paper that you are using as a reference (if so, provide a citation)? Are there any other resources you need, but haven't figured out how to obtain yet? Could you benefit from access to any special machines?

## GOALS AND DELIVERABLES. Describe the deliverables or goals of your project.

This is by far the most important section of the proposal:

Separate your goals into what you PLAN TO ACHIEVE (what you believe you must get done to have a successful project and get the grade you expect) and an extra goal or two that you HOPE TO ACHIEVE if the project goes really well and you get ahead of schedule. It may not be possible to state precise performance goals at this time, but we encourage you be as precise as possible. If you do state a goal, give some justification of why you think you can achieve it. (e.g., I hope to speed up my starter code 10x, because if I did it would run in real-time.)
If applicable, describe the demo you plan to show at the parallelism computation (will it be an interactive demo? will you show an output of the program that is really neat? will you show speedup graphs?). Specifically, what will you show us that will demonstrate you did a good job?
If your project is an analysis project, what are you hoping to learn about the workload or system being studied? What question(s) do you plan to answer in your analysis?
Systems project proposals should describe what the system will be capable of and what performance is hoped to be achieved.

## Platform Choice 
The core engine of mxnet is primarily written in C++, and it uses Python to interact with end user to define machine learning policies. We'll implement the module in both languages. 

## Schedule
* Week 1: project proposal, background study, reviewing existing codebase 
* Week 2: basic performance benchmark 
* Week 3: 
SCHEDULE. Produce a schedule for your project. Your schedule should have at least one item to do per week. List what you plan to get done each week from now until the parallelism competition in order to meet your project goals. Keep in mind that due to other classes, you'll have more time to work some weeks than others (work that into the schedule). You will need to re-evaluate your progress at the end of each week and update this schedule accordingly. Note the intermediate checkpoint deadline is April 16th. In your schedule we encourage you to be precise as precise as possible. It's often helpful to work backward in time from your deliverables and goals, writing down all the little things you'll need to do (establish the dependencies!).
