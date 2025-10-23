Sheng-An Yu  934556177

## 1 Hands-on Exploration of the Income Dataset

1. 
    Q: What percentage of the training data has a positive label (>50K)? (This is known as the positive %). What about the dev set? Does it make sense given your knowledge of the average US per capita income? (0.5 pts)

    ```
        $ cat income.train.5k.csv | cut -f 11 -d ',' | sort | uniq -c
        3749 <=50K 
        1251 >50K 
        1 target
    ```
    1251/(3749+1251)=0.2502
    25% has a positive label for training data.
    ``` 
        $ cat income.dev.csv | cut -f 11 -d ',' | sort | uniq -c
        764 <=50K
        236 >50K
    ```
    236/(236+764)=0.236
    23.6% of the dev data has a positive label.
    It makes sense to me, because only a small portion of people has high income.


2. 
    Q: What are the youngest and oldest ages in the training set? What are the least and most amounts of hours per week do people in the training set work? (0.5 pts)

    ```
        $ cat income.train.5k.csv | cut -f 2 -d ',' | sort | uniq
    ```
    The youngest is 17 and the oldest is 90.

    ``` 
        $ cat income.train.5k.csv | cut -f 9 -d ',' | sort | uniq -c | sort -nk2 
    ```
    
    The least amount of hours is 1 hour, the most amount of hours is 99.


3. 
    Q: Why do we need to binarize all categorical fields? (0.5 pts)

    Binarizing turns each category into a separate binary feature, allowing the model to interpret categorical differences without implying any numeric order or distance between categories.


    Q: Why we do not want to binarize the two numerical fields, age and hours? (0.5 pts)

    Numerical fields already have meaningful numeric values and order. Binarizing them would destroy this information and increase the number of features unnecessarily, making learning less efficient and less accurate.


4. 
    Q: How should we deal with the two numerical fields? Just as is, or normalize them (say, age / 100)? (0.5 pts)

    We should normalize the numerical fields so their scale is comparable to the categorical features. If we leave age and hours unscaled, their large numeric ranges could dominate distance calculations. However, normalizing by age/100 gives a maximum difference of 1, while categorical fields have a max distance of 2 — so we may need to scale them appropriately to ensure all fields contribute equally to the model.


5. 
    Q: How many features do you have in total (i.e., the dimensionality)? Hint: around 90. (Instead, if you binarize all fields, it would be around 230; see Part 2, Q3). Note: id and target are not features. (0.5 pts)

    92




## 2 Data Preprocessing and Feature Extraction I: Naive Binarization (3.5 pts)

1. Pandas and Data Loading.

2. Binarization in Pandas.
    
    Question: Although pandas.get_dummies() is very handy for one-hot encoding, it’s absolutely impossible to be used in machine learning. Why? (0.5 pts)

    Because get_dummies() creates columns only for categories seen in the current data, the resulting features can differ between training and test sets. ML models require the same feature structure across all datasets, so inconsistent columns make it unusable for a full ML pipeline.


3. Binarization in Scikit-Learn.

    Question: After implementing the naive binarization to the real training set (NOT the toy set), what is the feature dimension? Does it match with the result from Part 1 Q5? (0.25 pts) Note: target is not a feature!

    The feature dimension is 230. This does not match the primary answer of 92 from Part 1 Q5. However, this outcome was predicted by the hint in Part 1 Q5.


4. Fit k-NN via Scikit-Learn.

    Questions:
    (a) Evaluate k-NN on both the training and dev sets and report the error rates and predicted positive rates for k from 1 to 100 (odd numbers only, for tie-breaking), e.g., something like: k=1 train_err xx.x% (+:xx.x%) dev_err xx.x% (+:xx.x%) k=3 ... ... k=99 ...

    k=1	    train_err: 0.015 (+:0.251)	dev_err: 0.232 (+:0.248)
    k=3	    train_err: 0.118 (+:0.230)	dev_err: 0.179 (+:0.215)
    k=5	    train_err: 0.145 (+:0.225)	dev_err: 0.168 (+:0.204)
    k=7	    train_err: 0.154 (+:0.217)	dev_err: 0.166 (+:0.204)
    k=9	    train_err: 0.165 (+:0.217)	dev_err: 0.168 (+:0.204)
    k=11	train_err: 0.169 (+:0.206)	dev_err: 0.169 (+:0.189)
    k=13	train_err: 0.169 (+:0.201)	dev_err: 0.167 (+:0.183)
    k=15	train_err: 0.171 (+:0.200)	dev_err: 0.167 (+:0.183)
    k=17	train_err: 0.172 (+:0.196)	dev_err: 0.161 (+:0.183)
    k=19	train_err: 0.174 (+:0.193)	dev_err: 0.162 (+:0.184)
    k=21	train_err: 0.173 (+:0.191)	dev_err: 0.162 (+:0.180)
    k=23	train_err: 0.174 (+:0.193)	dev_err: 0.164 (+:0.184)
    k=25	train_err: 0.174 (+:0.189)	dev_err: 0.162 (+:0.172)
    k=27	train_err: 0.174 (+:0.188)	dev_err: 0.165 (+:0.179)
    k=29	train_err: 0.176 (+:0.183)	dev_err: 0.165 (+:0.175)
    k=31	train_err: 0.178 (+:0.184)	dev_err: 0.162 (+:0.180)
    k=33	train_err: 0.174 (+:0.183)	dev_err: 0.162 (+:0.176)
    k=35	train_err: 0.175 (+:0.184)	dev_err: 0.165 (+:0.171)
    k=37	train_err: 0.177 (+:0.182)	dev_err: 0.158 (+:0.174)
    k=39	train_err: 0.176 (+:0.180)	dev_err: 0.159 (+:0.181)
    k=41	train_err: 0.179 (+:0.182)	dev_err: 0.162 (+:0.180)
    k=43	train_err: 0.174 (+:0.182)	dev_err: 0.161 (+:0.179)
    k=45	train_err: 0.175 (+:0.181)	dev_err: 0.163 (+:0.183)
    k=47	train_err: 0.176 (+:0.181)	dev_err: 0.159 (+:0.181)
    k=49	train_err: 0.179 (+:0.176)	dev_err: 0.162 (+:0.176)
    k=51	train_err: 0.179 (+:0.175)	dev_err: 0.160 (+:0.176)
    k=53	train_err: 0.180 (+:0.179)	dev_err: 0.163 (+:0.177)
    k=55	train_err: 0.179 (+:0.181)	dev_err: 0.158 (+:0.178)
    k=57	train_err: 0.182 (+:0.181)	dev_err: 0.164 (+:0.176)
    k=59	train_err: 0.177 (+:0.179)	dev_err: 0.160 (+:0.176)
    k=61	train_err: 0.179 (+:0.180)	dev_err: 0.161 (+:0.175)
    k=63	train_err: 0.181 (+:0.179)	dev_err: 0.165 (+:0.179)
    k=65	train_err: 0.182 (+:0.178)	dev_err: 0.161 (+:0.179)
    k=67	train_err: 0.183 (+:0.178)	dev_err: 0.157 (+:0.175)
    k=69	train_err: 0.179 (+:0.178)	dev_err: 0.159 (+:0.173)
    k=71	train_err: 0.180 (+:0.176)	dev_err: 0.160 (+:0.174)
    k=73	train_err: 0.183 (+:0.179)	dev_err: 0.161 (+:0.171)
    k=75	train_err: 0.183 (+:0.176)	dev_err: 0.159 (+:0.173)
    k=77	train_err: 0.181 (+:0.176)	dev_err: 0.158 (+:0.176)
    k=79	train_err: 0.181 (+:0.177)	dev_err: 0.158 (+:0.174)
    k=81	train_err: 0.180 (+:0.176)	dev_err: 0.161 (+:0.173)
    k=83	train_err: 0.179 (+:0.176)	dev_err: 0.160 (+:0.174)
    k=85	train_err: 0.181 (+:0.176)	dev_err: 0.162 (+:0.174)
    k=87	train_err: 0.181 (+:0.178)	dev_err: 0.157 (+:0.175)
    k=89	train_err: 0.182 (+:0.175)	dev_err: 0.158 (+:0.174)
    k=91	train_err: 0.181 (+:0.172)	dev_err: 0.161 (+:0.173)
    k=93	train_err: 0.183 (+:0.174)	dev_err: 0.162 (+:0.172)
    k=95	train_err: 0.181 (+:0.176)	dev_err: 0.160 (+:0.172)
    k=97	train_err: 0.183 (+:0.174)	dev_err: 0.159 (+:0.169)
    k=99	train_err: 0.181 (+:0.175)	dev_err: 0.159 (+:0.171)

    Best k found: 67 with dev error: 0.157


    Q: what’s your best error rate on dev? Which k achieves this best error rate? (Hint: 1-NN dev error should be∼23% and the best dev error should be∼16%). (1 pt)

    The best error rate on the dev set is 15.7%.
    This error rate was achieved by value of k: k=67 


    (b) Q: When k = 1, is training error 0%? Why or why not? Look at the training data to confirm your answer. (0.5 pts)

    No, the k=1 training error is 1.5%, not 0%.

    This occurs because the training data has duplicate entries—individuals with identical features but conflicting income labels (>50K and <=50K). This forces the model to make an error even when the nearest neighbor is an exact match.


    (c) Q: What trends (train and dev error rates and positive ratios, and running speed) do you    observe with increasing k? (0.75 pts)

    - The training error rises because the model becomes less overfit.
    - The dev error follows a U-shaped curve, decreasing to an optimal point before rising again due to underfitting.
    - The predicted positive ratios decrease as the majority negative class begins to dominate larger neighbor groups.
    - The running speed slows slightly because more neighbors must be sorted for each prediction.


    (d) Q: What does k= ∞ actually do? Is it extreme overfitting or underfitting? What about k = 1? (0.5 pts)

    When k=∞, the model always predicts the majority class of the entire training set, completely ignoring local patterns. This is extreme underfitting.    

    When k=1, the model bases its prediction on a single neighbor, "memorizing" the training data, including its noise. This is extreme overfitting.


    (e) Using your best model (in terms of dev error rate), predict the semi-blind test data, and submit it to Kaggle (follow instructions from Part 5). What are your error rate and ranking on the public leaderboard? Take a screenshot. Hint: your public error rate should be∼18.5%. (extra 0.5 pts)

    [Screenshot: figures/2.4.e.png]


## 3 Data Preprocessing and Feature Extraction II: Smart Binarization (3 pts)

1. 
    Question: Re-execute all experiments with varying values of k (Part 2, Q 4a) and report the new results. Do you notice any performance improvements compared to the initial results? If so, why? If not, why do you think that is? (1.5 pts) (Hint: 1-NN dev error should be∼27% and the best dev error should be∼21%)
    
    Feature dimension after smart binarization: 92

    k=1	    train_err: 0.015 (+:0.251)	dev_err: 0.269 (+:0.273)
    k=3	    train_err: 0.129 (+:0.248)	dev_err: 0.240 (+:0.252)
    k=5	    train_err: 0.155 (+:0.231)	dev_err: 0.237 (+:0.255)
    k=7	    train_err: 0.165 (+:0.229)	dev_err: 0.233 (+:0.233)
    k=9	    train_err: 0.184 (+:0.221)	dev_err: 0.221 (+:0.217)
    k=11	train_err: 0.187 (+:0.219)	dev_err: 0.219 (+:0.217)
    k=13	train_err: 0.192 (+:0.218)	dev_err: 0.221 (+:0.217)
    k=15	train_err: 0.187 (+:0.213)	dev_err: 0.213 (+:0.207)
    k=17	train_err: 0.197 (+:0.215)	dev_err: 0.216 (+:0.202)
    k=19	train_err: 0.194 (+:0.210)	dev_err: 0.220 (+:0.206)
    k=21	train_err: 0.199 (+:0.203)	dev_err: 0.223 (+:0.201)
    k=23	train_err: 0.202 (+:0.196)	dev_err: 0.220 (+:0.198)
    k=25	train_err: 0.206 (+:0.197)	dev_err: 0.227 (+:0.195)
    k=27	train_err: 0.207 (+:0.192)	dev_err: 0.220 (+:0.186)
    k=29	train_err: 0.211 (+:0.187)	dev_err: 0.220 (+:0.182)
    k=31	train_err: 0.210 (+:0.182)	dev_err: 0.219 (+:0.185)
    k=33	train_err: 0.213 (+:0.180)	dev_err: 0.218 (+:0.178)
    k=35	train_err: 0.215 (+:0.175)	dev_err: 0.212 (+:0.174)
    k=37	train_err: 0.218 (+:0.173)	dev_err: 0.213 (+:0.179)
    k=39	train_err: 0.217 (+:0.167)	dev_err: 0.215 (+:0.183)
    k=41	train_err: 0.213 (+:0.163)	dev_err: 0.220 (+:0.180)
    k=43	train_err: 0.219 (+:0.154)	dev_err: 0.221 (+:0.173)
    k=45	train_err: 0.221 (+:0.153)	dev_err: 0.218 (+:0.164)
    k=47	train_err: 0.220 (+:0.150)	dev_err: 0.226 (+:0.166)
    k=49	train_err: 0.218 (+:0.145)	dev_err: 0.216 (+:0.154)
    k=51	train_err: 0.221 (+:0.144)	dev_err: 0.218 (+:0.154)
    k=53	train_err: 0.224 (+:0.141)	dev_err: 0.218 (+:0.146)
    k=55	train_err: 0.227 (+:0.138)	dev_err: 0.223 (+:0.141)
    k=57	train_err: 0.227 (+:0.135)	dev_err: 0.218 (+:0.148)
    k=59	train_err: 0.225 (+:0.132)	dev_err: 0.224 (+:0.136)
    k=61	train_err: 0.228 (+:0.130)	dev_err: 0.227 (+:0.137)
    k=63	train_err: 0.227 (+:0.131)	dev_err: 0.227 (+:0.135)
    k=65	train_err: 0.228 (+:0.131)	dev_err: 0.226 (+:0.138)
    k=67	train_err: 0.230 (+:0.127)	dev_err: 0.229 (+:0.131)
    k=69	train_err: 0.229 (+:0.130)	dev_err: 0.226 (+:0.138)
    k=71	train_err: 0.231 (+:0.124)	dev_err: 0.229 (+:0.125)
    k=73	train_err: 0.229 (+:0.124)	dev_err: 0.225 (+:0.125)
    k=75	train_err: 0.230 (+:0.122)	dev_err: 0.229 (+:0.119)
    k=77	train_err: 0.228 (+:0.121)	dev_err: 0.221 (+:0.115)
    k=79	train_err: 0.230 (+:0.119)	dev_err: 0.221 (+:0.113)
    k=81	train_err: 0.233 (+:0.119)	dev_err: 0.224 (+:0.114)
    k=83	train_err: 0.232 (+:0.116)	dev_err: 0.219 (+:0.115)
    k=85	train_err: 0.233 (+:0.115)	dev_err: 0.225 (+:0.113)
    k=87	train_err: 0.234 (+:0.112)	dev_err: 0.218 (+:0.110)
    k=89	train_err: 0.233 (+:0.114)	dev_err: 0.223 (+:0.111)
    k=91	train_err: 0.233 (+:0.111)	dev_err: 0.227 (+:0.105)
    k=93	train_err: 0.233 (+:0.110)	dev_err: 0.229 (+:0.105)
    k=95	train_err: 0.234 (+:0.112)	dev_err: 0.225 (+:0.111)
    k=97	train_err: 0.234 (+:0.113)	dev_err: 0.223 (+:0.109)
    k=99	train_err: 0.233 (+:0.112)	dev_err: 0.228 (+:0.106)

    Best k found: 35 with dev error: 0.212

    No, there is NO performance improvement compared to the naive binarization results. In fact, the smart binarization performs significantly worse:

    - Naive binarization (Part 2): 1-NN dev error = 23.2%, best dev error = 15.7% (k=67)
    - Smart binarization (Part 3): 1-NN dev error = 26.9%, best dev error = 21.2% (k=35)
    
    The numerical features (age: 17-90, hours: 1-99) have much larger ranges than binary categorical features (0 or 1), so they dominate the distance calculations. This makes k-NN ignore the categorical information, which causing worse performance than naive binarization.


2. 
    Question: Again, rerun all experiments with varying values of k and report the results (Part 2, Q 4a). Do you notice any performance improvements? If so, why? If not, why do you think that is? (1.5 pts) (Hint: 1-NN dev error should be∼24% and the best dev error should be∼14-15%)
    
    Feature dimension after smart binarization with scaling: 92

    k=1	    train_err: 0.015 (+:0.251)	dev_err: 0.239 (+:0.271)
    k=3	    train_err: 0.115 (+:0.240)	dev_err: 0.191 (+:0.259)
    k=5	    train_err: 0.137 (+:0.240)	dev_err: 0.179 (+:0.243)
    k=7	    train_err: 0.143 (+:0.240)	dev_err: 0.168 (+:0.242)
    k=9	    train_err: 0.154 (+:0.236)	dev_err: 0.160 (+:0.226)
    k=11	train_err: 0.161 (+:0.236)	dev_err: 0.164 (+:0.208)
    k=13	train_err: 0.164 (+:0.236)	dev_err: 0.163 (+:0.219)
    k=15	train_err: 0.164 (+:0.231)	dev_err: 0.159 (+:0.219)
    k=17	train_err: 0.166 (+:0.228)	dev_err: 0.156 (+:0.218)
    k=19	train_err: 0.168 (+:0.224)	dev_err: 0.162 (+:0.210)
    k=21	train_err: 0.171 (+:0.223)	dev_err: 0.158 (+:0.210)
    k=23	train_err: 0.171 (+:0.223)	dev_err: 0.156 (+:0.216)
    k=25	train_err: 0.170 (+:0.223)	dev_err: 0.152 (+:0.212)
    k=27	train_err: 0.170 (+:0.221)	dev_err: 0.156 (+:0.208)
    k=29	train_err: 0.170 (+:0.220)	dev_err: 0.150 (+:0.208)
    k=31	train_err: 0.170 (+:0.218)	dev_err: 0.153 (+:0.209)
    k=33	train_err: 0.172 (+:0.217)	dev_err: 0.155 (+:0.213)
    k=35	train_err: 0.172 (+:0.215)	dev_err: 0.154 (+:0.208)
    k=37	train_err: 0.171 (+:0.213)	dev_err: 0.147 (+:0.207)
    k=39	train_err: 0.173 (+:0.212)	dev_err: 0.146 (+:0.208)
    k=41	train_err: 0.173 (+:0.209)	dev_err: 0.143 (+:0.205)
    k=43	train_err: 0.174 (+:0.208)	dev_err: 0.149 (+:0.205)
    k=45	train_err: 0.177 (+:0.208)	dev_err: 0.148 (+:0.206)
    k=47	train_err: 0.177 (+:0.202)	dev_err: 0.154 (+:0.200)
    k=49	train_err: 0.181 (+:0.201)	dev_err: 0.153 (+:0.201)
    k=51	train_err: 0.179 (+:0.201)	dev_err: 0.154 (+:0.200)
    k=53	train_err: 0.179 (+:0.199)	dev_err: 0.153 (+:0.199)
    k=55	train_err: 0.179 (+:0.200)	dev_err: 0.154 (+:0.202)
    k=57	train_err: 0.182 (+:0.200)	dev_err: 0.156 (+:0.200)
    k=59	train_err: 0.180 (+:0.199)	dev_err: 0.155 (+:0.199)
    k=61	train_err: 0.180 (+:0.198)	dev_err: 0.156 (+:0.200)
    k=63	train_err: 0.179 (+:0.199)	dev_err: 0.156 (+:0.198)
    k=65	train_err: 0.178 (+:0.200)	dev_err: 0.154 (+:0.196)
    k=67	train_err: 0.177 (+:0.199)	dev_err: 0.154 (+:0.198)
    k=69	train_err: 0.179 (+:0.199)	dev_err: 0.152 (+:0.200)
    k=71	train_err: 0.180 (+:0.197)	dev_err: 0.152 (+:0.200)
    k=73	train_err: 0.178 (+:0.199)	dev_err: 0.150 (+:0.200)
    k=75	train_err: 0.178 (+:0.197)	dev_err: 0.149 (+:0.199)
    k=77	train_err: 0.178 (+:0.197)	dev_err: 0.147 (+:0.195)
    k=79	train_err: 0.178 (+:0.197)	dev_err: 0.150 (+:0.196)
    k=81	train_err: 0.177 (+:0.198)	dev_err: 0.151 (+:0.195)
    k=83	train_err: 0.178 (+:0.197)	dev_err: 0.154 (+:0.194)
    k=85	train_err: 0.177 (+:0.196)	dev_err: 0.154 (+:0.194)
    k=87	train_err: 0.177 (+:0.196)	dev_err: 0.153 (+:0.195)
    k=89	train_err: 0.179 (+:0.196)	dev_err: 0.154 (+:0.196)
    k=91	train_err: 0.179 (+:0.196)	dev_err: 0.152 (+:0.196)
    k=93	train_err: 0.179 (+:0.197)	dev_err: 0.152 (+:0.192)
    k=95	train_err: 0.178 (+:0.197)	dev_err: 0.154 (+:0.194)
    k=97	train_err: 0.178 (+:0.197)	dev_err: 0.157 (+:0.195)
    k=99	train_err: 0.178 (+:0.196)	dev_err: 0.156 (+:0.194)

    Best k found: 41 with dev error: 0.143

    Yes, there is significant performance improvement with scaling! The scaled smart binarization performs better than both the unscaled smart binarization and the naive binarization:

    - Naive binarization (Part 2): 1-NN dev error = 23.2%, best dev error = 15.7% (k=67)
    - Smart binarization without scaling (Part 3.1): 1-NN dev error = 26.9%, best dev error = 21.2% (k=35)
    - Smart binarization with scaling (Part 3.2): 1-NN dev error = 23.9%, best dev error = 14.3% (k=41)
    
    By scaling numerical features to [0, 2] range using MinMaxScaler, we ensure that age and hours have comparable influence to the binary categorical features. This prevents numerical features from dominating the distance calculations, so k-NN can use all features effectively.


3. 
    Question: Again, using your new best model (in terms of dev error rate), predict the semi-blind test data, and submit it to Kaggle. What are your new error rate and ranking on the public leaderboard? Take a screenshot. Hint: your public error rate should improve to ∼17%. (extra 0.5 pts)

    [Screenshot: figures/3.3.png]


## 4 Implement your own k-Nearest Neighbor Classifiers (4.5 pts)

1. Distance Verification (sanity check).
    Question: Before implementing your k-NN classifier, try to verify the distances from your implementation with those from the sklearn implementation. What are the (Euclidean and Manhattan) distances between the query person above (the first in dev set) and the top-3 people listed above? Report results from both sklearn and your own implementation. (0.5 pts)

    First person in dev set: id=5000, age=45, sector=Federal-gov, edu=Bachelors, marriage=Married-civ-spouse, occupation=Adm-clerical, race=White, sex=Male, hours=45, country=United-States, target=<=50K

    Top-3 closest neighbors (training indices): 4872, 4787, 2591

    Neighbor #1 (training index 4872): age=33, hours=42, same features except age and hours
    - Euclidean distance - sklearn: 0.334419, ours: 0.334419 ✓
    - Manhattan distance - sklearn: 0.389992, ours: 0.389992 ✓

    Neighbor #2 (training index 4787): age=47, hours=45, country=Germany (different)
    - Euclidean distance - sklearn: 1.415275, ours: 1.415275 ✓
    - Manhattan distance - sklearn: 2.054795, ours: 2.054795 ✓

    Neighbor #3 (training index 2591): age=48, hours=44, occupation=Prof-specialty (different)
    - Euclidean distance - sklearn: 1.416747, ours: 1.416747 ✓
    - Manhattan distance - sklearn: 2.102041, ours: 2.102600 ✓

    My implementation matches sklearn's results. For Euclidean distance, I used: sqrt(sum((x_i - y_i)^2)). For Manhattan distance, I used: sum(|x_i - y_i|).


2. Implement your own k-NN classifier
    (a) Q: Is there any work in training after the feature map (i.e., after all fields become features)? (0.25 pts)

    No, there is no training work in k-NN after the feature map. k-NN is a lazy learning algorithm that just stores the training data in memory. All computation happens at prediction time when we calculate distances to find nearest neighbors.


    (b) Q: What's the time complexity of k-NN to test one example (dimensionality d, size of training set |D|)? (0.75 pt) If you do not have a CS background, please state it here.

    The time complexity is O(|D| * d + |D| log |D|) or simplified to O(|D| * d) if we use argpartition instead of sorting.


    (c) Q: Do you really need to sort the distances first and then choose the top k? Hint: there is a faster way to choose top k without sorting. (0.5 pts)

    No, we don't need to sort all distances. We can use np.argpartition() instead of np.argsort().
    
    - np.argsort(): O(|D| log |D|) - sorts all distances completely
    - np.argpartition(distances, k): O(|D|) - partitions so k smallest elements are at the beginning, but not sorted among themselves
    
    Since we only need to find which k neighbors are closest (not their exact ranking), argpartition is sufficient and faster.


    (d) Q: What numpy tricks did you use to speed up your program so that it can be fast enough to print the training error? Hint: (i) broadcasting (such as matrix - vector); (ii) np.linalg.norm(..., axis=1); (iii) np.argsort() or np.argpartition(); (iv) slicing. The main idea is to do as much computation in the vector-matrix format as possible (i.e., the Matlab philosophy), and as little in Python as possible. (1 pt)

    I used these numpy tricks to vectorize the computation:

    1. **Broadcasting**: `diff = X_train - query_point` computes differences for all training points at once. X_train is (5000, 92) and query_point is (92,), broadcasting automatically computes (5000, 92) differences without Python loops.

    2. **np.linalg.norm(..., axis=1)**: `distances = np.linalg.norm(diff, axis=1)` computes Euclidean distance for all 5000 training examples in one vectorized operation instead of looping.

    3. **np.argpartition()**: `k_indices = np.argpartition(distances, k)[:k]` finds k nearest neighbors in O(n) time instead of O(n log n) with sorting.

    4. **Slicing**: `k_nearest_labels = y_train[k_indices]` efficiently extracts labels using array indexing instead of loops.

    These tricks avoid slow Python loops and use fast C-level numpy operations, making the code much faster.


    (e) Q: How many seconds does it take to print the training and dev errors for k = 99 on ENGR servers? Hint: use $ time python ... and report the user time instead of real time. (Mine was 14 seconds). (0.5 pts)

    User time: 3.96 seconds
    
    Results for k=99:
    - Training error: 0.178 (17.8%)
    - Dev error: 0.156 (15.6%)
    
    (Note: This was run on my local machine. The vectorized numpy implementation is quite fast.)



3. Redo the evaluation using Manhattan distance (for k = 1∼99). 
    Better or worse? (1 pt)

    k=1	    train_err: 0.015 (+:0.251)	dev_err: 0.240 (+:0.272)
    k=3	    train_err: 0.116 (+:0.239)	dev_err: 0.197 (+:0.261)
    k=5	    train_err: 0.140 (+:0.239)	dev_err: 0.176 (+:0.250)
    k=7	    train_err: 0.145 (+:0.240)	dev_err: 0.166 (+:0.240)
    k=9	    train_err: 0.155 (+:0.236)	dev_err: 0.162 (+:0.222)
    k=11	train_err: 0.162 (+:0.234)	dev_err: 0.163 (+:0.219)
    k=13	train_err: 0.165 (+:0.236)	dev_err: 0.165 (+:0.223)
    k=15	train_err: 0.168 (+:0.228)	dev_err: 0.163 (+:0.217)
    k=17	train_err: 0.169 (+:0.228)	dev_err: 0.155 (+:0.211)
    k=19	train_err: 0.170 (+:0.225)	dev_err: 0.160 (+:0.210)
    k=21	train_err: 0.170 (+:0.222)	dev_err: 0.166 (+:0.212)
    k=23	train_err: 0.171 (+:0.223)	dev_err: 0.162 (+:0.216)
    k=25	train_err: 0.170 (+:0.221)	dev_err: 0.157 (+:0.211)
    k=27	train_err: 0.169 (+:0.218)	dev_err: 0.158 (+:0.206)
    k=29	train_err: 0.168 (+:0.213)	dev_err: 0.160 (+:0.206)
    k=31	train_err: 0.170 (+:0.212)	dev_err: 0.159 (+:0.205)
    k=33	train_err: 0.170 (+:0.210)	dev_err: 0.158 (+:0.202)
    k=35	train_err: 0.169 (+:0.211)	dev_err: 0.151 (+:0.205)
    k=37	train_err: 0.172 (+:0.209)	dev_err: 0.146 (+:0.206)
    k=39	train_err: 0.174 (+:0.208)	dev_err: 0.143 (+:0.205)
    k=41	train_err: 0.174 (+:0.211)	dev_err: 0.141 (+:0.205)
    k=43	train_err: 0.174 (+:0.208)	dev_err: 0.146 (+:0.204)
    k=45	train_err: 0.177 (+:0.203)	dev_err: 0.149 (+:0.199)
    k=47	train_err: 0.178 (+:0.201)	dev_err: 0.154 (+:0.202)
    k=49	train_err: 0.177 (+:0.199)	dev_err: 0.154 (+:0.200)
    k=51	train_err: 0.179 (+:0.199)	dev_err: 0.155 (+:0.197)
    k=53	train_err: 0.178 (+:0.197)	dev_err: 0.154 (+:0.198)
    k=55	train_err: 0.179 (+:0.196)	dev_err: 0.154 (+:0.198)
    k=57	train_err: 0.178 (+:0.196)	dev_err: 0.150 (+:0.198)
    k=59	train_err: 0.179 (+:0.197)	dev_err: 0.148 (+:0.198)
    k=61	train_err: 0.178 (+:0.198)	dev_err: 0.149 (+:0.195)
    k=63	train_err: 0.179 (+:0.198)	dev_err: 0.149 (+:0.197)
    k=65	train_err: 0.177 (+:0.197)	dev_err: 0.153 (+:0.195)
    k=67	train_err: 0.178 (+:0.198)	dev_err: 0.152 (+:0.196)
    k=69	train_err: 0.177 (+:0.198)	dev_err: 0.152 (+:0.196)
    k=71	train_err: 0.176 (+:0.196)	dev_err: 0.154 (+:0.194)
    k=73	train_err: 0.177 (+:0.196)	dev_err: 0.152 (+:0.192)
    k=75	train_err: 0.179 (+:0.197)	dev_err: 0.154 (+:0.194)
    k=77	train_err: 0.179 (+:0.198)	dev_err: 0.156 (+:0.194)
    k=79	train_err: 0.180 (+:0.198)	dev_err: 0.159 (+:0.195)
    k=81	train_err: 0.179 (+:0.196)	dev_err: 0.157 (+:0.193)
    k=83	train_err: 0.179 (+:0.198)	dev_err: 0.156 (+:0.188)
    k=85	train_err: 0.178 (+:0.198)	dev_err: 0.153 (+:0.189)
    k=87	train_err: 0.178 (+:0.198)	dev_err: 0.155 (+:0.191)
    k=89	train_err: 0.179 (+:0.197)	dev_err: 0.152 (+:0.190)
    k=91	train_err: 0.179 (+:0.196)	dev_err: 0.154 (+:0.192)
    k=93	train_err: 0.181 (+:0.196)	dev_err: 0.155 (+:0.189)
    k=95	train_err: 0.179 (+:0.196)	dev_err: 0.157 (+:0.191)
    k=97	train_err: 0.179 (+:0.196)	dev_err: 0.156 (+:0.192)
    k=99	train_err: 0.180 (+:0.196)	dev_err: 0.154 (+:0.186)

    Best k found: 41 with dev error: 0.141

    Comparison:
    - Euclidean distance (Part 3.2): 1-NN dev error = 23.9%, best dev error = 14.3% (k=41)
    - Manhattan distance (Part 4.3): 1-NN dev error = 24.0%, best dev error = 14.1% (k=41)

    Manhattan distance is slightly better! The best dev error improved from 14.3% to 14.1%. Both distance metrics found k=41 as optimal. Manhattan distance may work better because it's less sensitive to outliers in individual features compared to Euclidean distance's squared differences.

    

## 5 Deployment

Q1: At which k and with which distance did you achieve the best dev results? (0.25 pts)

    k=41 with Manhattan distance


Q2: What's your best dev error rates and the corresponding positive ratios? (0.25 pts)

    Best dev error: 14.1%
    Corresponding positive ratio: 20.5%


Q3: What's the positive ratio on test? (0.25 pts)

    Test positive ratio: 20.8%


Q4: What's your best rank on the public leaderboard? Take a screenshot. How many submissions did you use?

    [Screenshot: figures/ensemble.png]


## 6 Observations (2.5 pts)

1. 
    Q: Summarize the major drawbacks of k-NN that you observed by doing this HW. There are a lot! (1 pt) Hint: The most obvious one is: Why are all fields treated equally? Which field should be more important?

    1) All fields are treated equally, though features like education should be more important for income prediction 
    2) Computationally expensive, requiring distance calculations to all training examples
    3) Sensitive to feature scaling 
    4) Memory-inefficient by storing all training data 
    5) Performance heavily depends on choosing the correct k value


2. 
    Q: Do you observe in this HW that best-performing models tend to exaggerate the existing bias in the training data? Is it due to overfitting or underfitting? Is this a potentially social issue? (1.5 pts) Hint: for example, compare the true positive % vs. your predicted positive % on the dev set. What about the positive % given gender? (e.g., for all females in the dev set, compare the true positive % and your predicted one.) Or race?

    Yes, my best model underestimates high income across all groups. Females suffer most: true positive 12.7% but predicted only 6.7%. Asian-Pacific Islanders face severe underestimation (39.5% vs 23.7%). This is due to underfitting—larger k creates smoother boundaries that compress minority patterns. This is a serious social issue because such models perpetuate discrimination in hiring and loans.


## 7 Extra Credit: Visualization of Dev Error Rates (2 pts)

The visualization compares dev error rates for all three preprocessing methods (using Euclidean distance):

1. **Naive Binarization** (Part 2): All features binarized, including numerical ones
2. **Smart Binarization** (Part 3.1): Categorical binarized, numerical kept as-is  
3. **Smart Binarization + Scaling** (Part 3.2): Categorical binarized, numerical scaled to [0, 2]

![Extra Credit Plot](figures/extra_credit_plot.png)




## Debriefing (required in your report)
1.  Approximately how many hours did you spend on this assignment?

    20 hours

2. Would you rate it as easy, moderate, or difficult?

    Moderate

3. Did you work on it mostly alone, or mostly with other people?

    Alone

4. How deeply do you feel you understand the material it covers (0%–100%)?

    70%

5. Any other comments?

    No