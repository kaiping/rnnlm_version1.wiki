# RNN for Language Modeling
----

## Overall Framework  

The whole RNN language model implemented in SINGA can be seen in Figure (?). In this model, given the current input word, the next 
word is predicted, and the training objective is to maximize the probability of predicting the next word correctly. The performance metric - perplexity per word is employed in this language model. It should be noted that minimizing the perplexity value is equivalent to maximizing the probability of correct prediction. Please refer to this [page] [1] to find more about perplexity.

In this RNN language model, 7 layers are implemented specific for this application, including 1 data layer which will fetch data records from the data shard below, 2 parser layers, 3 neuron layers and 1 loss layer ([more details for layers][2]). After illustrating the data shard and how to create the data shard for this application, we will dicuss the configuration and functionality of each layer layer-wise as follows.



## Data Shard
Example files for RNN can be found in "SINGA_ROOT/examples/rnnlm", which we assume to be WORKSPACE.

(a) Define your own record. Please refer to [Data Preparation][3] for details.

Records for RNN example are defined in "user.proto" as an extension.

    package singa;

    import "common.proto";  // Record message for SINGA is defined
    import "job.proto";     // Layer message for SINGA is defined

    extend Record {
        optional WordClassRecord wordclass = 101;
        optional SingleWordRecord singleword = 102;
    }

    message WordClassRecord {
        optional int32 class_index = 1; // the index of this class
        optional int32 start = 2; // the index of the start word in this class;
        optional int32 end = 3; // the index of the end word in this class
    }

    message SingleWordRecord {
        optional string word = 1;
        optional int32 word_index = 2;   // the index of this word in the vocabulary
        optional int32 class_index = 3;   // the index of the class corresponding to this word
    }

(b) Download raw data

This example downloads rnnlm-0.4b from [www.rnnlm.org][4] by a command 

    make download

The raw data is stored in a folder "rnnlm-0.4b/train" and "rnnlm-0.4b/test".

(c) Create data shard for training and testing

Data shards (e.g., "shard.dat") will be created in "rnnlm_class_shard", "rnnlm_vocab_shard", "rnnlm_word_shard_train" and "rnnlm_word_shard_test" by a command

    make create


## RnnlmDataLayer

In order to improve the computation speed when predicting the next word, all words in the vocabulary are divided into classes. Then during the prediction process, firstly the class of the next word is predicted. Next, inside the predicted class, the next word is predicted.

This RnnlmDataLayer is in charge of reading the information from both a class shard and a word shard. Then a parameter - window_size is configured in this layer. Some important configuration parameters in this layer (set in job.proto [file][2]) are shown below.

     message RnnlmDataProto { 
      required string class_path = 1;
      required string word_path = 2;
      required int32 window_size = 3;
    }
### Configuration

### Functionality

## RnnlmWordParserLayer
### Configuration

### Functionality

## RnnlmClassParserLayer
### Configuration

### Functionality

## RnnlmWordInputLayer
### Configuration

### Functionality

## RnnlmInnerProductLayer
### Configuration

### Functionality

## RnnlmSigmoidLayer
### Configuration

### Functionality

## RnnlmComputationLayer
### Configuration

### Functionality



## Define Layers

Similar to records, layers are also defined in "user.proto" as an extension.

    package singa;

    import "common.proto";  // Record message for SINGA is defined
    import "job.proto";     // Layer message for SINGA is defined

    //For implementation of RNNLM application
    extend LayerProto {
        optional RnnlmComputationProto rnnlmcomputation_conf = 201;
        optional RnnlmSigmoidProto rnnlmsigmoid_conf = 202;
        optional RnnlmInnerproductProto rnnlminnerproduct_conf = 203;
        optional RnnlmWordinputProto rnnlmwordinput_conf = 204;
        optional RnnlmDataProto rnnlmdata_conf = 207;
    }

    // 1-Message that stores parameters used by RnnlmComputationLayer
    message RnnlmComputationProto {
        optional bool bias_term = 1 [default = true];  // use bias vector or not
    }

    // 2-Message that stores parameters used by RnnlmSigmoidLayer
    message RnnlmSigmoidProto {
        optional bool bias_term = 1 [default = true];  // use bias vector or not
    }

    // 3-Message that stores parameters used by RnnlmInnerproductLayer
    message RnnlmInnerproductProto {
        required int32 num_output = 1;  // number of outputs for the layer
        optional bool bias_term = 30 [default = true];  // use bias vector or not
    }

    // 4-Message that stores parameters used by RnnlmWordinputLayer
    message RnnlmWordinputProto {
        required int32 word_length = 1;  // vector length for each input word
        optional bool bias_term = 30 [default = true];  // use bias vector or not
    }

    // 5-Message that stores parameters used by RnnlmWordparserLayer - nothing needs to be configured
    //message RnnlmWordparserProto {
    //}

    // 6-Message that stores parameters used by RnnlmClassparserLayer - nothing needs to be configured
    //message RnnlmClassparserProto {
    //}

    // 7-Message that stores parameters used by RnnlmDataLayer
    message RnnlmDataProto {
        required string class_path = 1;   // path to the data file/folder, absolute or relative to the workspace
        required string word_path = 2;
        required int32 window_size = 3;   // window size.
    }


### Configure Job

Job configuration is written in "job.conf".

Note: Extended field names should be embraced with square-parenthesis [], e.g., [singa.rnnlmdata_conf].


### Run Training

Start training by the following commands

    cd SINGA_ROOT
    ./bin/singa-run.sh -workspace=examples/rnnlm





  
  












## Layer Configuration and Functionality





[1]: https://en.wikipedia.org/wiki/Perplexity
[2]: http://singa.incubator.apache.org/docs/layer.html
[3]: http://singa.incubator.apache.org/docs/data.html
[4]: www.rnnlm.org


[2]: https://github.com/kaiping/incubator-singa/blob/rnnlm/src/proto/job.proto











