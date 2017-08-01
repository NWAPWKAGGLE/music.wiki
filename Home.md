<br />
This project is made to generate music with a rnn-gan model.
<hr />

# Dependencies

* tensorflow 1.2
* python-midi (feature-python-3 branch)
* python 3.5.x
* tqdm
* numpy
* glob

# The Model
Our model processes midi files into note on, note off timestamp events for 156 notes. A Generative LSTM is used to produce the next timestamp by training it to predict P(**v**<sub>i+1</sub>|**v**<sub>i</sub>...**v**<sub>0</sub>). 

A discriminative model will be used to further train the model.