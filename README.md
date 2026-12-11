# Contract Review Challenge

### 👥 **Team Members**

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

- Developed a machine learning model using Hugging Face Transformers to address classifying risk in legal contracts.
- Achieved a macro F1 score of 0.76, an improvement from our baseline macro F1 of 0.65.
- Built a risk layer with advisor feedback that assigns risk scores to contracts.

---

## 👩🏽‍💻 **Setup and Installation**

* Clone the repository via `git clone https://github.com/Break-Through-Tech/Accenture-1S-contract-review-challenge`
* Install libraries with `pip install -r requirements.txt`
* Pull model files via `git lfs pull`

---

## 🏗️ **Project Overview**

- This project is part of the Fall AI Studio portion of Break Through Tech's AI Program.
- Our host company, Accenture is a leading global professional services company that provides a broad range of services and solutions in strategy, consulting, technology, and operations.
- Our project helps Accenture address the bottleneck legal and procurement teams face when manually reviewing tens of thousands of contracts a year to find the small number of clauses that carry meaningful risk, enabling reviewers to prioritize which contracts to open first.

---

## 📊 **Data Exploration**

**Dataset**

[CUAD v1](https://www.atticusprojectai.org/cuad/) (Contract Understanding Atticus Dataset) from The Atticus Project: 510 commercial contracts with 13,823 expert-annotated spans across 41 categories, in SQuAD-style JSON. We use the official contract-level split (408 train / 102 test). This EDA uses only the train file (`train_separate_questions.json`), which has 408 contracts, 41 clause categories, and 11,180 annotated clause spans.

**Approach**

- Category analysis: frequency, imbalance ratios, and co-occurrence (lift) across categories.
- Length analysis: contract length in words and tokens (`bert-base-uncased`), and clause span length in words and tokens.
- Position analysis: where priority clauses appear within a contract.
- Priority categories (10): Cap On Liability, Termination For Convenience, Governing Law, Anti-Assignment, Change Of Control, Renewal Term, Exclusivity, Non-Compete, Notice Period To Terminate Renewal, Liquidated Damages.
 
#### Visualizations

<table>
  <tr>
    <td align="center">
      <b>Category Frequency</b><br>
      <img src="https://github.com/user-attachments/assets/8eaa2076-b331-4ced-bc25-cc88b0e6d799" width="400" alt="Category frequency">
    </td>
    <td align="center">
      <b>Median Clause Span Length (Words)</b><br>
      <img src="https://github.com/user-attachments/assets/af1fc7b6-9779-423d-8591-5a2b9e49c183" width="400" alt="Median clause span length by category">
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center">
      <b>Class Imbalance (Priority Categories)</b><br>
      <img src="https://github.com/user-attachments/assets/70fc9b3c-4d7c-4463-9504-15b526991963" width="400" alt="Class imbalance">
    </td>
    <td align="center">
      <b>Contract Length (Tokens)</b><br>
      <img src="https://github.com/user-attachments/assets/fc4801a1-2906-4aa6-adc5-e05d24313eb3" width="400" alt="Contract length in tokens">
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center">
      <b>Clause Position in Contract</b><br>
      <img src="https://github.com/user-attachments/assets/a554f899-ac41-4ecb-bdda-1faace6ff466" width="400" alt="Clause position">
    </td>
    <td align="center">
      <b>Co-Occurrence Normalized by Popularity (Lift)</b><br>
      <img src="https://github.com/user-attachments/assets/efa9ad39-81cf-432e-8ffa-7a4bdc278671" width="400" alt="Lift heatmap">
    </td>
  </tr>
</table>

#### Key Insights

- **Imbalance:** Priority categories range from 86.8% positive (Governing Law) to 11.5% (Liquidated Damages, 7.7:1 negative-to-positive).
- **Length:** The median contract is 7,301 tokens, and 97.1% exceed 512 tokens, so nearly every contract must be chunked.
- **Clause size:** Priority clauses have median spans of 27-50 words, and only 2 of 2,754 exceed 450 tokens. The risk is a clause split across a chunk boundary, not a clause that is too long.
- **Position:** Median position runs from 0.21 (Exclusivity) to 0.83 (Governing Law), so position can be a feature but not a rule.
- **Overlap:** All 98 Uncapped Liability contracts also have Cap On Liability, and 82.8% of its spans overlap, so it was left out of scope.
- **Co-occurrence:** Notice Period + Renewal Term is the strongest link (lift 2.69): 99% of contracts with a Notice Period also have a Renewal Term.

#### Challenges

- Class imbalance, which will be steeper at chunk level than at contract level
- Contracts far longer than the 512-token limit
- Rare categories give noisy results (Liquidated Damages has only 47 positive contracts)
- Indemnification, Confidentiality, and Dispute Resolution have no CUAD label, so the scope was revised

#### Assumptions

- A category is *positive* for a contract if at least one annotated answer exists
- Tokens are counted with `bert-base-uncased`
- Clause position is counted per span, so contracts with many spans weigh more
- Metadata categories (Document Name, Parties, dates) are out of scope because they carry no risk for a reviewer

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

## 🙏 **Acknowledgements**

Thanks to Lipika Mukherjee, our Challenge Advisor, and Julio Contreras, our AI Studio coach, for all their support!
