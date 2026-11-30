# Lab 3 - Deep Learning (NLP with PyTorch)

Mohamed Ait Ezzaouite - Master MBD, FST Tanger

Prof. Lotfi Elaachak

This repo has my work for Lab 3. There are two notebooks:

- `Lab3_Part1.ipynb` : Arabic dataset + RNN, Bi-RNN, GRU and LSTM
- `Lab3_Part2_GPT2.ipynb` : fine-tuning GPT-2 for text generation

I ran everything on Google Colab with the T4 GPU.


## Part 1

### Collecting the data

For the topic I went with cybersecurity since it's my field. I scraped Arabic paragraphs with requests and BeautifulSoup from Arabic Wikipedia, Al Jazeera, Sky News Arabia, Hespress and BBC Arabic. I didn't want only cybersecurity texts, because then every score would be high and the model wouldn't learn anything. So I also took pages that are a bit related (networks, internet, tech news) and pages that have nothing to do with it (football, Moroccan cuisine, random news).

In the end I had 2419 paragraphs.

The hardest part was the score (0 to 10). There's no ready-made label for "relevance", so I had to compute it. At first I only used the TF-IDF similarity between each paragraph and a short description of the topic, but almost everything ended up between 1 and 2, which was useless. So I mixed two things: 60% depends on where the paragraph comes from, and 40% on the similarity. After that the scores went from 0.5 to 9, and the averages made sense (8.05 for the cyber pages, 4.83 for the semi-related ones, 2.06 for the rest).

To be honest, these labels are automatic, not made by a human. The models learn my scoring rule, so keep that in mind when reading the results.

### Preprocessing

What I did on the Arabic text, in order:

1. normalization (removing the tashkeel and tatweel, أ/إ/آ become ا, ى becomes ي, ة becomes ه)
2. keeping only Arabic letters
3. splitting into words, then removing stopwords with NLTK
4. stemming with ISRI

I also tested lemmatization with Qalsadi. It gives real words, while the stemmer gives roots like حسب for حاسوب, but it was slow and got some words wrong after normalization (امن became منا). So I kept the stemmer. It brought the vocabulary down from 23046 to 5523 words, which helps a lot with a small dataset.

For the discretization I cut the scores into 3 classes: low (<3.5), medium (3.5-6.5) and high (>6.5). After that, 70/15/15 split, vocabulary built on train only, padding to 78 tokens.

### Models and results

I wrote one PyTorch class that can be a RNN, Bi-RNN, GRU or LSTM depending on the parameters (embedding -> recurrent layer -> linear). For each one I tried hidden size 64 and 128 with learning rate 1e-3 and 3e-3, with early stopping on the validation loss, and kept the best one.

Results on the test set:

| Model | RMSE | MAE | R2 | Accuracy | F1 | BLEU |
|---|---|---|---|---|---|---|
| baseline (predicts the mean) | 2.44 | 2.09 | 0.00 | 0.37 | 0.18 | 0.06 |
| RNN | 1.95 | 1.53 | 0.36 | 0.58 | 0.56 | 0.43 |
| Bi-RNN | 1.77 | 1.40 | 0.47 | 0.61 | 0.59 | 0.47 |
| GRU | 1.46 | 1.14 | 0.64 | 0.69 | 0.69 | 0.58 |
| LSTM | 1.49 | 1.16 | 0.63 | 0.68 | 0.68 | 0.53 |

GRU came out best, with LSTM right behind it (the difference is really small). The simple RNN is clearly worse. In the training curves it stays around 2.0 and doesn't go further, which I think is the vanishing gradient problem: by the end of a 78-word text it has forgotten the beginning. Making it bidirectional helped a bit, but not as much as the gates in GRU/LSTM.

About BLEU: it's normally used for translation or generated text, so it doesn't really fit here. I computed it on the sequences of predicted classes because the lab asks for it, but it basically follows the accuracy.


## Part 2 - GPT-2

Small note: the lab says to install pytorch-transformers, but that package became `transformers` (Hugging Face) and the old one doesn't install on Colab anymore, so I used the new one. It's the same GPT-2.

For the dataset I scraped English Wikipedia articles about computer security, malware, cryptography and cyberattacks, which gave 3517 paragraphs (around 279k words). I kept 10% for validation.

Then I took the pre-trained `gpt2` (124M parameters) and fine-tuned it for 3 epochs, AdamW with lr 5e-5, blocks of 128 tokens. It took about 5 min.

| | perplexity | BLEU |
|---|---|---|
| before | 44.27 | 0.0017 |
| after | 31.64 | 0.0015 |

The perplexity went down a good amount, so the model got used to this kind of text. Most of the improvement happened in the first epoch; after the second it didn't really move. BLEU stayed the same, and I think that's normal: there are many good ways to continue a paragraph, so comparing word by word with only one of them doesn't say much.

Here's what it generated for "A firewall is":

> A firewall is designed to be simple and secure, but can compromise the integrity of an enterprise network. It provides protection against intrusion by third parties who will attempt to breach it or steal data from its server infrastructure...

It really sounds like a security article. But for another prompt it wrote that Microsoft developed SSL to "encrypt data at rest in plaintext", which is wrong (and doesn't even make sense). So it learned how people write about security, not what's actually true.


## What I learned

Honestly, most of the time went into the data, not the models. Scraping, cleaning and especially figuring out how to give a score took longer than training. And when my first scores were all stuck around 1-2, no model could have done anything with that.

Arabic needs more preprocessing than I expected. The same word can show up in a lot of forms, so without normalization and stemming the vocabulary just explodes.

Comparing the four models made the vanishing gradient problem a lot clearer than in the course. You can actually see the RNN getting stuck while GRU and LSTM keep improving.

Also, I added a baseline that always predicts the average, and I'm glad I did. Without it I wouldn't know if 1.46 RMSE is good or not.

For GPT-2, what surprised me is how fast fine-tuning works (5 minutes) because the model already knows English. But I also saw that a model can write very convincing text that's completely false, so you have to be careful with what it generates.

Last thing: metrics need to fit the task. BLEU didn't help me much here, perplexity was way more useful.


## Limitations

- the scores are generated automatically, not annotated by people
- the dataset is small (~2.4k texts), so the results could change a bit with another seed
- a few Wikipedia citation marks like `[ 13 ]` stayed in the GPT-2 data, I didn't catch them in the cleaning


## Tools

Python, PyTorch, Hugging Face Transformers, BeautifulSoup, NLTK, Qalsadi, scikit-learn, Google Colab
