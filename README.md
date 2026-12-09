# Contract Review Challenge

### 👥 **Team Members**

**Example:**

| Name                 | GitHub Handle | Contribution                                                             |
|----------------------|---------------|--------------------------------------------------------------------------|
| Johnson Jasson       | @Jhoncho517   | Data split and class imbalance                                           |
| Elizabeth Li         | @elizabethzli | Fine-tune transformer and build risk layer                               |
| Anika Tasmin         | @anikat786    | EDA on class imbalance                                                   |
| Aidana Kudaibergenova| @aidushaFrank | Building a chunking strategy                                             |
| Denise Reyes Lujan   | @dr4511       | Initial Data Analysis                                                    |
| Dat Le               | @DatLe721     | Building a chunking strategy                                             |

---

## 🎯 **Project Highlights**

**Example:**

- Developed a machine learning model using Hugging Face Transformers to address classifying risk in legal contracts.
- Achieved a macro F1 score of 0.76, an improvement from our baseline macro F1 of 0.65.
- Generated actionable insights to inform business decisions at Accenture.

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

---

## 🏗️ **Project Overview**

**Describe:**

- This project is part of the Fall AI Studio portion of Break Through Tech's AI Program.
- Our host company, Accenture is a leading global professional services company that provides a broad range of services and solutions in strategy, consulting, technology, and operations.
- Our project helps Accenture address the bottleneck legal and procurement teams face when manually reviewing tens of thousands of contracts a year to find the small number of clauses that carry meaningful risk, enabling reviewers to prioritize which contracts to open first.

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

* Baseline model: TF-IDF with Linear SVC
* Final model: LegalBERT transformer fine-tuned on training data
* Rule-based regex risk layer
* Used existing CUAD train/test splits, further split the validation set from the training set while ensuring no data leakage, validation set was 20% of training set


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Macro F1: 0.76
* Macro recall: 0.68
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

**You might consider addressing the following (as applicable):**

* Try section-aware chunking
* Address class-imbalance in transformer classification
* Use fine-tuned thresholds for each category
* Train risk layer instead of using regex rules
* LLM generated explanations
* Including all 41 categories instead of just 10

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thanks to Lipika Mukherjee, our Challenge Advisor, and Julio Contreras, our AI Studio coach, for all their support!
