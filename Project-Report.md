# Performance Optimization of Recurrent Neural Network Training on GPUs 

Your proposal should include the following basic sections. Not all the sub-bullets apply to all projects, but they are given as examples/suggestions of issues to address. You are also encouraged to provide more detail if you wish. Note that some of the information in your final writeup can be pulled directly from your proposal if it is still accurate.

## SUMMARY. 
> ``A short (no more than a paragraph) project summary. If applicable, the summary should list your project deliverables (including what you plan to show at the parallelism competition) and what machines they ran on.``

> ``Example: We implemented smooth particle hydrodynamics in CUDA on the GPU and in ISPC on the CPU and compared the performance of the two implementations.``
> ``Example: We parallelized a chess bot. Our 64 core implementation on Blacklight achieves a 40x speedup and won several games on an internet chess server.``
> ``Example: We accelerated image processing operations using the GPU. Given the speed of our implementation, we demonstrate that a brute-force approach to breaking CAPTCHAS is effective.``

We achieved **5.2x** speedup of RNN training on multiple GPU's by model parallel and bucketing techniques on a dataset of approximately 1 million words.


## BACKGROUND. 
Describe the algorithm, application, or system you parallelized in computer science terms. (Recall our discussion from the last day of class.) Figure(s) would be really useful here.

What are the key data structures?
What are the key operations on these data structures?
What are the algorithm's inputs and outputs?
What is the part that computationally expensive and could benefit from parallelization?
Break down the workload. Where are the dependencies in the program? How much parallelism is there? Is it data-parallel? Where is the locality? Is it amenable to SIMD execution?



## APPROACH. 
> Tell us how your implementation works. Your description should be sufficiently detailed to provide the course staff a basic understanding of your approach. Again, it might be very useful to include a figure here illustrating components of the system and/or their mapping to parallel hardware.

> Describe the technologies used. What language/APIs? What machines did you target?
> Describe how you mapped the problem to your target parallel machine(s). IMPORTANT: How do the data structures and operations you described in part 2 map to machine concepts like cores and threads. (or warps, thread blocks, gangs, etc.)
> Did you change the original serial algorithm to enable better mapping to a parallel machine?
> If your project involved many iterations of optimization, please describe this process as well. What did you try that did not work? How did you arrive at your solution? The notes you've been writing throughout your project should be helpful here. Convince us you worked hard to arrive at a good solution.
> If you started with an existing piece of code, please mention it (and where it came from) here.

### Bucketing

TODO: Add description 

Before Bucketing 
<img width="536" alt="screen shot 2016-05-06 at 10 32 30 pm" src="https://cloud.githubusercontent.com/assets/5545640/15089798/78d98476-13da-11e6-901f-3e4a7173a271.png">

After Bucketing

<img width="546" alt="screen shot 2016-05-06 at 10 29 37 pm" src="https://cloud.githubusercontent.com/assets/5545640/15089789/1414a930-13da-11e6-9fe6-3b8f9029ea19.png">
### Data Parallel 

### Model Parallel 

## RESULTS. 
> How successful were you at achieving your goals? We expect results sections to differ from project to project, but we expect your evaluation to be very thorough (your project evaluation is a great way to demonstrate you understood topics from this course). Here are a few ideas:

> If your project was optimizing an algorithm, please define how you measured performance. Is it wall-clock time? Speedup? An application specific rate? (e.g., moves per second, images/sec)
> Please also describe your experimental setup. What were the size of the inputs? How were requests generated?
> Provide graphs of speedup or execute time. Please precisely define the configurations being compared. Is your baseline single-threaded CPU code? It is an optimized parallel implementation for a single CPU?
> Recall the importance of problem size. Is it important to report results for different problem sizes for your project? Do different workloads exhibit different execution behavior?
> IMPORTANT: What limited your speedup? Is it a lack of parallelism? (dependencies) Communication or synchronization overhead? Data transfer (memory-bound or bus transfer bound). Poor SIMD utilization due to divergence? As you try and answer these questions, we strongly prefer that you provide data and measurements to support your conclusions. If you are merely speculating, please state this explicitly. Performing a solid analysis of your implementation is a good way to pick up credit even if your optimization efforts did not yield the performance you were hoping for.
> Deeper analysis: Can you break execution time of your algorithm into a number of distinct components. What percentage of time is spent in each region? Where is there room to improve?
> Was your choice of machine target sound? (If you chose a GPU, would a CPU have been a better choice? Or vice versa.)




Speedup of Model Parallel and Data Parallel 
DP [10-60], 32, 8 layer, 400 200
<img width="546" alt="screen shot 2016-05-06 at 8 24 25 pm" src="https://cloud.githubusercontent.com/assets/5545640/15088982/9b412454-13c8-11e6-928e-a37e93a2b888.png">




## REFERENCES. 
Tensorflow 
https://www.tensorflow.org/versions/r0.8/tutorials/seq2seq/index.html#bucketing-and-padding


## LIST OF WORK BY EACH STUDENT. 
If your project is a team project, please list the work performed by each partner. If you do not feel comfortable placing this information on a public web page, you may email the course staff this information directly. Alternatively, you can simply state: "equal work was performed by both project members."

