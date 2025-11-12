# CSI 480 Problem Set 7

In this problem set, you will use the naive bayes algorithm to classify a two-category data set of your own choosing.

You are provided a working naive bayes classifier in `ps7.py`. It includes examples of it working on two data sets:
- `sms.csv` which is a data set of SMS messages labeled as spam or not spam (Source [here](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)). The messages are classified as either spam or not spam.
- `Police_Incidents_2022.csv` which is a data set of police incidents in the city of Burlington in 2022 (Source [here](https://city-of-burlington-vt-open-data-burlingtonvt.hub.arcgis.com/pages/public-safety)). The incidents are classified as either crash (car accident) or other.

Your task in this problem set is to use the provided code (and your tweaks) to classify another data set into two categories. You will need to:
- Identify a data set of at least 200 data points that you want to classify that is not similar to either of the above data sets
- Preprocess the data set to make it suitable for classification
- Train the naive bayes classifier on the data set
- Test the naive bayes classifier on a testing set of at least 20 data points for each class of the data set
- Achieve an accuracy of classification for both classes of greater than 50% (so each class individually must have a >50% accuracy)

Please make sure to include your data set in your repository. You can use any two-category data set you want, as long as it is not a crime data set or a text message data set (I want you to think through how to do this on another kind of data). You can use a data set that you have already used in a previous problem set, but you must preprocess it differently for this problem set. Here are some ideas for data sets (I'm not sure these will all work, but they are ideas; it is your responsibility to try different data sets until you can find one you can classify accurately):
- Classify movie reviews as positive or negative
- Classify news articles as either political or not political
- Classify the bodies of your own emails as either sent by you or received by you
- Classify a meal based on its ingredients, calories, etc. as either breakfast or not breakfast
- Classify the characteristics of produce as either fruit or vegetable
- Classify the characteristics of a vehicle as either a truck or a car

You may modify the provided algorithm to achieve a higher accuracy rate in any way you would like (as you'll notice I had to in the case of the probabilities for the crime data set), as long as it is still a naive bayes classifier and it is still code you wrote and not library code.

In order to test the data set, of course it will need to be labeled. For example, you will need to know that movie reviews are positive or negative before you can test the classifier.

**Since this is a more free-form problem set than the previous problem sets, please pay special attention to the rules below.**

## Rules

1. You must complete this problem set individually. You can discuss it with a friend, but you should not be copying their code or looking at their code.
2. You may not use any external libraries, just the Python standard library.
3. You must use a data set that you have created or found that is not about crime or text messages.
4. Your data set must have at least 200 total data points and when you split it up, each of your class's testing sets should have at least 20 data points.
5. Do not accidentally include the data labels (spam or ham for example) in the data that is used for training. The labels are just used for splitting the data set and testing it.
6. You must use the provided naive bayes classifier code as a starting point. You may modify it in any way you would like, as long as it is still a naive bayes classifier and it is still code you wrote and not library code.
7. You must achieve a 50% accuracy for the classification of each of the two classes of the data set.
8. Your accuracy should still be above 50% when you change the training/testing split of the data set by shuffling.
9. Please cite all sources including GitHub Copilot for non-trivial snippets.

## Setup

1. Create your own **private** repository from this repo by hitting the "Use this template" button at the top of the page
2. Add me (@davecom) as a collaborator on your **private** repository.
3. Make sure the assignment is trivial to run for me. I should be able to run `python ps7.py` and it should run your code and show your accuracy output.
4. Submit the link to your private repository on Canvas.

## Grading

You will receive full credit on this problem set if you have followed all of the rules above and achieved the 50% accuracy rate for each class. If you do not achieve the accuracy or violated one of the rules, I will holistically provide partial credit based on examining your code. Plagiarism will result in a 0 for the problem set.

## Note on Repository Access

This repository should stay private. If you make it public, you are possibly providing your solution to other students taking the class. Generally the problem sets in this class are not great portfolio projects because they are too small, or contain a significant portion of code that is not your own and therefore do not demonstrate your skill. Please keep your repository private so other students can't use your solution.
