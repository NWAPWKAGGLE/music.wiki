<br />
This project is made to generate music with a rnn-gan model.
It is still in development and may change frequently.
<hr />

# Dependencies

* python 3.5.x
* TensorFlow 1.2 (incl. NumPy)
* python-midi (feature/python-3 branch)
* tqdm

# The Model
Our model processes midi files into note on, note off timestamp events for 156 notes (13 octaves). A Generative LSTM (**G(x)**) is used to produce the next timestamp by asking it to predict a likely next note given some random noise and the LSTM cell state (previous notes). P(**v<sub>n</sub>**| **sample(gaussian_distribution)**, **state**). Generated sequences are then fed into a Discriminative LSTM (**D(x)**). **D(x)** is trained to correctly classify real samples of music from the fake generated samples. The generator is trained simultaneously to fool the discriminator.

# Training
The model is trained on a collection of [classical piano midi files](http://www.piano-midi.de/). Currently only Beethoven.

## Loss functions
### Generator
minimize(-mean(log(**D(G(noise))**)))
### Discriminator
minimize(-mean(log(**D(x)**) + log(1 - **D(G(noise))**)))