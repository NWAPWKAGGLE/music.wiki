<br />
This project is made to generate music with a rnn-gan model.
<hr />

# Dependencies

* python 3.5.x
* TensorFlow 1.2 (incl. NumPy)
* python-midi (feature/python-3 branch)
* tqdm

# The Model
Our model processes midi files into note on, note off timestamp events for 156 notes. A Generative LSTM is used to produce the next timestamp by training it to predict a likely next note given some random noise and the LSTM cell state (previous notes). P(**v<sub>n</sub>**| **sample(gaussian_distribution)**, **state**). 


# Training
The model is trained on a collection of [classical piano midi files](http://www.piano-midi.de/). Currently only Beethoven.
The RMSPropsOptimizer is used instead of AdamOptimizer or Gradient Descent because it appeared empirically more effective in testing.
The network is trained using a many to many relationship where an entire song is fed through recursively for the expected output of the whole song with each output note shifted t-1. This allows it to efficiently learn to model entire songs.

# Generating cohesive and thematic pieces
One major failure of most music generation models is that they lack the ability to develop longer running themes and dependencies that make a composition feel as if it is a single work. This is expected because of the general difficulty of training models to develop long term dependencies. However, another aspect that may add to this is that many music generation models are trained as predictors of the next note, not to generate an entire piece. We will attempt to train it with both methods, giving the rnn an output to stop a piece, and training it after a discriminator both during generation of single timestamps, and with the entire piece.