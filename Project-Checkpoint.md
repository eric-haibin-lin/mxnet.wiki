# What we've achieved so far
----------------------------

In the past 2 weeks, we have implemented a general bucket-based training scheduler for PennTreeBank model based on mxnet framework. With this training scheduler, we have achieved 1.3x speedup on a dataset of approximately 1 million words. Furthermore, our bucket-based approach is designed for general purpose and can be applied to other training task easily. Right now we are actively working with author of mxnet to integrate out approach into mxnet framework. In the coming weeks, if possible, we will test our approach's speed up in a English-German translation task in a distributed training situation.

We have also gone through the model parallel based mxnet framework and plan to write a optimized data loader for it.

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
![](https://cloud.githubusercontent.com/assets/5545640/14548483/2677ce06-0285-11e6-8cfe-24a16465119e.png)
![](https://cloud.githubusercontent.com/assets/5545640/14548485/29a94b90-0285-11e6-8364-b8f814ca043d.png)



# What is XXX section
-------------------------
After reading the previous 2 sections, you must have not understand any of it. Because it is just too hard explain what we have done and GPU-based speedup terms within in short paragraph. In this section we will focus on explaining some terms of it.

## What is LSTM
==========================
Christopher Olah has a [great blog post](http://colah.github.io/posts/2015-08-Understanding-LSTMs/) about LSTM with beautiful and clear illustrations. So we will not repeat the definition and explanation of what an LSTM cell is here. 

## What is problem we are attacking
==========================



- Describe how you are doing with respect to the goals and deliverables stated in your proposal. Do you still believe you will be able to produce all your deliverables? If not, why? What about the "nice to haves"? In your checkpoint writeup we want a new list of goals that you plan to hit for the Parallelism competition.
- What do you plan to show at the parallelism competition? Will it be a demo? Will it be a graph?
- Do you have preliminary results at this time? If so, it would be great to included them in your checkpoint write-up.
- List the issues that concern you the most. Are there any remaining unknowns (things you simply don't know how to solve, or resource you don't know how to get) or is it just a matter of coding and doing the work? If you do not wish to put this information on a public web site you are welcome to email the staff directly.
[Optionally] schedule a meeting with the course staff to discuss progress