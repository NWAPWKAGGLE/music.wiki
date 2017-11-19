<br />
This project is made to generate music with a rnn-gan model.
It is still in development and may change frequently.
<hr />

# Dependencies

* python 3.5.x
* TensorFlow 1.4 (incl. NumPy)
* mido
* tqdm

# The Model
Our model processes midi files into 4-vectors for each note, formatted <note, velocity, time on, wait time>. This format gives the generator large amounts of freedom to use chords and dynamics. A Generative LSTM (**G(x)**) is used to produce the next note vector by predicting a likely next note given some random noise and the LSTM cell state (encoded information from previous notes). P(**v<sub>n</sub>**| **sample(uniform distribution)**, **state**). Generated sequences are then fed into a Discriminative LSTM (**D(x)**). **D(x)** is trained to correctly classify real samples of music from the fake generated samples. The generator is trained simultaneously to fool the discriminator.

# Training
The model is trained on a collection of [classical piano midi files](http://www.piano-midi.de/), as well as a large number of classical music midi files obtained from other locations.

## Loss functions
### Generator
minimize(-mean(log(**D(G(noise))**)))
### Discriminator
minimize(-mean(log(**D(x)**) + log(1 - **D(G(noise))**)))