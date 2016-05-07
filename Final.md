# Abstract

- How to speedup lstm training
- How to speedup lstm training on multi-GPU
	
	
-------------------------------

# Using Bucketing to Speed Up LSTM Training
The problem we are targeting on is how to speed up lstm training?

## What is LSTM
blog picture, etc. Already have.

## Padding data leads to unnecessary workload

- Unrolling new lstm for every new batch brings huge overhead.
- What people usually do is padding non-meaning(0 in word embedding) to sequences equal length in a single batch in SGD
- a picture here
- Padding provokes large unnecessary workloads
- (If we can have a picture here, it will be great)

## Bucketing is a good idea by gathering sequences of similar length

- Bucketing is to collect sequences of similar length in the same training batch so as to reduce unnecessary workload.
- A picture
- Meanwhile, unrolled LSTM models can share memory space across batches.
- Recent works, e.g. Torch, have introduced bucketing.

## Auto-generating buckets from data gets the best speed up on LSTM training.

- We use greedy algorithm to read the data's distribution and generate buckets automatically.
- From the figure we can see that bucketing helps in various situation and auto-generated fine-grained buckets scores the best.
- A picture.


-----------------------


# Using Data Parallelism or Model Parallelism to train RNN on multi GPU.

## Training LSTM on multi GPU is beneficial while challenging.

-beneficial: easy to see
-challenging: from paper.
-2 way: DP or MP

## DP 101

-picture
-illustration
-benefit: easy to implement
-benefit: good workload balance

## DP does not scale well on GPU

-picture: DP does not scale well
-communication is the main reason
-memory usage is bad too.

## Raising batch size will do little help
- 2 picture

## MP 101: Using multi GPU as a pipeline 

- copy

## MP scales better than DP

- memory is better, (data)
- lower sync cost
- Communication cost is lower, (table data)

## Experiments results prove MP scales better.

- resutls

## Implementing MP requires good knowledge of workload

- assigning MP on multi GPU is tricky
- table results

## Final Conclusion: MP > DP in training RNN on multi GPU.

- a table and explainnation