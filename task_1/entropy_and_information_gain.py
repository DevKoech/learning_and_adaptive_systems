import math
from collections import Counter

# Function to calculate entropy
def entropy(data):
    total = len(data)
    counts = Counter(data)
    
    ent = 0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)
    
    return ent

# Function to calculate information gain
def information_gain(dataset, feature_index, target_index):
    # Total entropy
    total_entropy = entropy([row[target_index] for row in dataset])
    
    # Get unique values of the feature
    values = set([row[feature_index] for row in dataset])
    weighted_entropy = 0
    for value in values:
        subset = [row for row in dataset if row[feature_index] == value]
        prob = len(subset) / len(dataset)
        subset_entropy = entropy([row[target_index] for row in subset])
        weighted_entropy += prob * subset_entropy
    
    return total_entropy - weighted_entropy

# Example dataset (Outlook, Temperature, Humidity, Wind, PlayTennis)
data = [
    ["Sunny","Hot","High","Weak","No"],
    ["Sunny","Hot","High","Strong","No"],
    ["Overcast","Hot","High","Weak","Yes"],
    ["Rain","Mild","High","Weak","Yes"],
    ["Rain","Cool","Normal","Weak","Yes"],
    ["Rain","Cool","Normal","Strong","No"],
    ["Overcast","Cool","Normal","Strong","Yes"],
    ["Sunny","Mild","High","Weak","No"],
    ["Sunny","Cool","Normal","Weak","Yes"],
    ["Rain","Mild","Normal","Weak","Yes"],
    ["Sunny","Mild","Normal","Strong","Yes"],
    ["Overcast","Mild","High","Strong","Yes"],
    ["Overcast","Hot","Normal","Weak","Yes"],
    ["Rain","Mild","High","Strong","No"]
]

features = ["Outlook", "Temperature", "Humidity", "Wind"]

# Calculate IG for each feature
for i, feature in enumerate(features):
    ig = information_gain(data, i, 4)
    print(f"{feature}: {ig:.3f}")
