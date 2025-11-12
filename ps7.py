import csv
import string
from pathlib import Path
from random import shuffle

# Read a CSV file
# Creating a data set of crashes and other incidents
# CSV Columns We're Using:
#   2: call_type
#   6: call_origin
#   7: mental_health
#   8: drug_related
#   10: alcohol_related
#   12: area_name
#   15: hour
def read_crime_CSV(file_path: Path, species: str = "") -> tuple[list[list[str]], list[list[str]]]:
    with open(file_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        crashes = []
        others = []
        
        for row in reader:
            incident_tokens = []
            incident_tokens.append(row[6])
            if "1" in row[7]:
                incident_tokens.append("mental_health")
            else:
                incident_tokens.append("not_mental_health")
            if "1" in row[8]:
                incident_tokens.append("drug_related")
            else:
                incident_tokens.append("not_drug_related")
            if "1" in row[10]:
                incident_tokens.append("alcohol_related")
            else:
                incident_tokens.append("not_alcohol_related")
            incident_tokens.append(row[12])
            if "am" in row[15]:
                incident_tokens.append("morning")
            else:
                incident_tokens.append("night")
            if "Crash" in row[2]:
                crashes.append(incident_tokens)
            else:
                others.append(incident_tokens)
            
        return (crashes, others)

# Read a CSV file
# Creating a data set of spam and ham sms
# We're removing punctuation and converting each message to lowercase
def read_sms_CSV(file_path: Path, species: str = "") -> tuple[list[list[str]], list[list[str]]]:
    with open(file_path, 'r', encoding="latin-1") as f:
        reader = csv.reader(f)
        header = next(reader)
        spam = []
        ham = []
        punctuation_table = str.maketrans(dict.fromkeys(string.punctuation)) 
        for row in reader:
            incident_tokens = row[1].lower().translate(punctuation_table).split()
            if "spam" in row[0]:
                spam.append(incident_tokens)
            else:
                ham.append(incident_tokens)
            
        return (spam, ham)

# Get the number of tokens in each category
def token_count(xs: list[list[str]]) -> dict[str, int]:
    tokens = {}
    for x in xs:
        for token in x:
            if token not in tokens:
                tokens[token] = 2 # minimum 1 even for unknowns, so start at 2 here
            else:
                tokens[token] += 1
    return tokens

def crime_run():
    p = Path(__file__).with_name('Police_Incidents_2022.csv')
    crashes, others = read_crime_CSV(p.absolute())
    shuffle(crashes)
    shuffle(others)
    # save 100 for test set
    training_crashes = crashes[:-100]
    test_crashes = crashes[-100:]
    training_others = others[:-100]
    test_others = others[-100:]
    # get token counts
    crash_tokens_counts = token_count(training_crashes)
    other_tokens_counts = token_count(training_others)
    num_crashes = len(training_crashes)
    num_others = len(training_others)
    total = num_crashes + num_others
    probability_crash = num_crashes / total
    probability_other = num_others / total
    # test accuracy
    # setting probability of class1 and class2 equally for this crime data set improves the results... interesting
    check_accuracy(crash_tokens_counts, other_tokens_counts, num_crashes, num_others, 1.0, 1.0, test_crashes, test_others, "crash", "other")

def sms_run():
    p = Path(__file__).with_name('sms.csv')
    spam, ham = read_sms_CSV(p.absolute())
    shuffle(spam)
    shuffle(ham)
    # save 100 for test set
    training_spam = spam[:-100]
    test_spam = spam[-100:]
    training_ham = ham[:-100]
    test_ham = ham[-100:]
    # get token counts
    spam_tokens_counts = token_count(training_spam)
    ham_tokens_counts = token_count(training_ham)
    num_spam = len(training_spam)
    num_ham = len(training_ham)
    total = num_spam + num_ham
    probability_spam = num_spam / total
    probability_ham = num_ham / total
    # test accuracy
    check_accuracy(spam_tokens_counts, ham_tokens_counts, num_spam, num_ham, probability_spam, probability_ham, test_spam, test_ham, "spam", "ham")

def likelihood_calculation(tokens_counts: dict[str, int], num_examples: int, total_probability: float, data: list[str]) -> float:
    likelihood = total_probability
    for token in data:
        # if the token is not there, we still provide a 1 so we're never multiplying by 0
        likelihood *= tokens_counts.get(token, 1) / num_examples
    return likelihood

def check_accuracy(class1_tokens_counts: dict[str, int], class2_tokens_counts: dict[str, int], class1_instances: int, class2_instances: int, class1_probability: float, class2_probability: float, class1_tests: list[list[str]], class2_tests: list[list[str]], class1_name: str, class2_name: str) -> None:
    class1_correct = 0
    class2_correct = 0
    for test in class1_tests:
        class1_likelihood = likelihood_calculation(class1_tokens_counts, class1_instances, class1_probability, test)
        class2_likelihood = likelihood_calculation(class2_tokens_counts, class2_instances, class2_probability, test)
        if class1_likelihood > class2_likelihood:
            class1_correct += 1
    print(f"{class1_name}_correct: {class1_correct}, {class1_name}_total: {len(class1_tests)}, {class1_name}_accuracy: {class1_correct / len(class1_tests)}")
    for test in class2_tests:
        class1_likelihood = likelihood_calculation(class1_tokens_counts, class1_instances, class1_probability, test)
        class2_likelihood = likelihood_calculation(class2_tokens_counts, class2_instances, class2_probability, test)
        if class2_likelihood > class1_likelihood:
            class2_correct += 1
    print(f"{class2_name}_correct: {class2_correct}, {class2_name}_total: {len(class2_tests)}, {class2_name}_accuracy: {class2_correct / len(class2_tests)}")

if __name__ == '__main__':
    print("Crime Run")
    crime_run()
    print("SMS Run")
    sms_run()