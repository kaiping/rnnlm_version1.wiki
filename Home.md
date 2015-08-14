# Layers In RNN Language Model  

----

## Overall Framework  

The whole RNN language model implemented in SINGA can be seen in Figure (?). In this model, given the current input word, the next 
word is predicted, and the training objective is to maximize the probability of predicting the next word correctly. The performance metric - perplexity per word is employed in this language model. _(Q1. Add a formula for PPL value?)_ It should be noted that minimizing the perplexity value is equivalent to maximizing the probability of correct prediction. Please refer to this [page] [1] to find more about perplexity.

In this RNN language model, 7 layers are implemented specific for this application, including 1 data layer, 2 parser layers and 4 layers for processing and computing. _(Q2. can say 3 neuron layers and 1 loss layer?)_ The configuration and functionality of each layer are demonstrated as follows.

[1]: https://en.wikipedia.org/wiki/Perplexity