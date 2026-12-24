"""Source of the evaluation set. Writes questions.json after checking every
evidence quote really appears on the page it claims.

Usage: python -m evaluation.make_questions

facts: every inner list is one required fact; any of its spellings counts.
"""

import json
import re

from src import config
from src.extraction import extract_pages

HB, CAL, ADM = "student_handbook_2024.pdf", "academic_calendar.pdf", "admissions.pdf"
LIFE, CON = "campus_life.pdf", "contact_information.pdf"
IT, SCH = "information_technology.pdf", "scholarships.pdf"

# (split, question, relevant pages, evidence quote on the first page, facts)
ANSWERABLE = [
    ("dev", "What scholarships are available for current undergraduate students?", [(HB, 42)],
     "‘Academic Excellence’ and ‘Special Talent’", [["academic excellence"], ["special talent"]]),
    ("dev", "What IELTS score do I need to get in?", [(ADM, 2)], "IELTS 5.5", [["5.5"]]),
    ("dev", "How do I contact IT support?", [(CON, 2)], "support@stamford.edu", [["support@stamford.edu", "2345"]]),
    ("dev", "How much does it cost to replace a lost student ID card?", [(HB, 10)], "300 THB per card", [["300"]]),
    ("dev", "When do the midterm exams start in term 2/2026?", [(CAL, 1), (CAL, 2)],
     "Mid-terms: Monday December 21", [["december 21", "21 december", "dec 21"]]),
    ("dev", "How much of my classes do I have to attend to be allowed to sit the final?", [(HB, 25)],
     "at least 75% of lectures", [["75"]]),
    ("dev", "Is the shuttle van from Huamak station free?", [(LIFE, 2)], "Fare: Free of charge", [["free"]]),
    ("dev", "What happens if I am caught cheating in a final exam?", [(HB, 29), (HB, 28)],
     "will receive an “F”", [["“f”", "\"f\"", " f ", "'f'", "fail"]]),
    ("dev", "Can I bring my dog to campus?", [(HB, 17)], "No pets are allowed inside Campus buildings",
     [["not allowed", "no pets", "cannot", "can't", "must not", "not permitted", "prohibited"]]),
    ("dev", "What GPA puts a student on academic probation?", [(HB, 33), (HB, 24)], "1.74 and below", [["1.74", "1.75"]]),
    ("dev", "Which company does the IT program partner with for internships?", [(IT, 1)], "collaborated with G-ABLE", [["g-able"]]),
    ("dev", "What is the email address of the registrar?", [(CON, 3), (HB, 23)], "registrar.bkk@stamford.edu", [["registrar.bkk@stamford.edu"]]),
    ("dev", "How many consecutive terms can I take off?", [(HB, 34)], "two consecutive terms can be dropped", [["two", "2"]]),
    ("dev", "What are the requirements for joining an exchange program?", [(HB, 38)], "completed 64 academic credits", [["64"], ["3.0"]]),
    ("dev", "How early must I arrive before an examination?", [(HB, 28)], "no less than five (5) minutes", [["five", "5"]]),
    ("dev", "Is there a coding club?", [(HB, 42)], "Stamford Syntax Club", [["syntax"]]),
    ("dev", "How many credits is the IT degree in total?", [(IT, 2)], "160 Credits", [["160"]]),
    ("dev", "What is the fine for smoking outside the smoking area the first time?", [(HB, 12)], "1st offense: 500 THB", [["500"]]),

    ("test", "What TOEFL iBT score is accepted for admission?", [(ADM, 2)], "TOEFL (IBT) 52", [["52"]]),
    ("test", "When are the final exams for term 2/2026?", [(CAL, 1), (CAL, 3)],
     "Finals: Monday February 15", [["february 15", "15 february", "feb 15"], ["february 19", "19 february", "feb 19", "19, 2027"]]),
    ("test", "What is the last day to withdraw from a course online in term 2/2026?", [(CAL, 3)],
     "Withdrawal", [["january 15", "15 january", "jan 15"]]),
    ("test", "Do I get my money back if I withdraw from a course?", [(HB, 25), (CAL, 3), (CAL, 2)],
     "will be refunded", [["no refund", "not be refunded", "none", "not refunded", "no,", "not get", "won't", "will not"]]),
    ("test", "What GPA do I need to graduate?", [(HB, 34), (HB, 33)], "cumulative GPA of at least 2.0", [["2.0"]]),
    ("test", "What cumulative GPA is needed for High Distinction?", [(HB, 35)], "not less than 3.5", [["3.5"]]),
    ("test", "Where can I see a counsellor about stress?", [(HB, 39), (HB, 8), (HB, 9)],
     "student counsellor", [["counsellor", "counselor", "counselling"]]),
    ("test", "What is the campus speed limit?", [(HB, 12)], "20 km/h", [["20"]]),
    ("test", "How long does it take to get a parking sticker?", [(HB, 12)], "three days", [["three", "3"]]),
    ("test", "Which GED score is required?", [(ADM, 1)], "minimum total score of 580", [["580"]]),
    ("test", "What percentage is needed for a B+?", [(HB, 30)], "80% - 84%", [["80"]]),
    ("test", "How long does a refund take to reach my bank account?", [(HB, 24)], "take up to 2", [["2 months", "two months"]]),
    ("test", "What should I do if I think my grade is wrong?", [(HB, 31)], "Grade Recheck Form", [["recheck", "re-check", "appeal"]]),
    ("test", "What are the opening hours of the Rama 9 campus?", [(HB, 18)], "8:30 am to 5:30 pm", [["8:30"], ["5:30", "17:30"]]),
    ("test", "What tools does the Innovation and Technology lab have?", [(IT, 1)], "drones, robots, virtual reality", [["drone", "robot", "virtual reality", "arduino"]]),
    ("test", "When was the university founded?", [(HB, 6)], "founded in 1995", [["1995"]]),
    ("test", "How do I pay for the van from MT Ramkhamhaeng and how much is it?", [(LIFE, 2)], "THB 30 per passenger", [["30"], ["driver"]]),
    ("test", "Who is the advisor for the Information Technology program?", [(HB, 21)], "Dr. Surekha Lanka", [["surekha", "lanka"]]),

    # Written after the first test run led to the table and citation fixes, so
    # that those fixes could be judged on questions they were not based on.
    ("holdout", "What letter grade do I get for 72%?", [(HB, 30)], "70% - 74%", [["c+"]]),
    ("holdout", "Who is the advisor for the Marketing program?", [(HB, 21)], "Ponglertnapakorn", [["ponglert"]]),
    ("holdout", "Who advises Public Administration students?", [(HB, 22)], "Dr. Woropong Sangpud", [["woropong", "sangpud"]]),
    ("holdout", "Which university offers a dual award with the Information Technology program?", [(HB, 36)],
     "Middlesex University, London, UK", [["middlesex"]]),
    ("holdout", "What does CT stand for in credit transfers?", [(HB, 37)], "Credits from Training", [["training"]]),
    ("holdout", "What is the phone extension for the registrar in Hua Hin?", [(CON, 3)], "3008(HuaHin)", [["3008"]]),
    ("holdout", "When will the grades for term 2/2026 be announced?", [(CAL, 4)], "Announcement", [["march 1", "1 march"]]),
    ("holdout", "Which months can I start the IT program?", [(IT, 1)], "Intakes: March, July, November",
     [["march"], ["july"], ["november"]]),
    ("holdout", "Can I transfer a course where I got a D?", [(HB, 37)], "must be C or higher", [["c or higher", "no"]]),
    ("holdout", "What should I wear to an exam?", [(HB, 28)], "business casual attire or their student uniform",
     [["business casual"], ["uniform"]]),
    ("holdout", "If my Thai visa is refused, how much is deducted from my refund?", [(HB, 24)], "7,500 Baht", [["7,500"]]),
    ("holdout", "Am I still insured after I graduate?", [(HB, 18)], "graduated will not be covered",
     [["not be covered", "no,", "no longer", "not covered", "cease", "not insured"]]),
]

UNANSWERABLE = [
    ("dev", "How much is the tuition fee per credit for the IT program?"),
    ("dev", "What is the Wi-Fi password on campus?"),
    ("dev", "What time does the library close on Fridays?"),
    ("dev", "How much does a dormitory room cost per month?"),
    ("dev", "Who won the football club tournament last year?"),
    ("dev", "What is the capital of France?"),
    ("test", "How much money does the Academic Excellence scholarship pay?"),
    ("test", "What is the deadline to apply for the Special Talent scholarship?"),
    ("test", "What is the salary of a lecturer at the university?"),
    ("test", "Does the university offer a degree in medicine?"),
    ("test", "What food is served in the canteen today?"),
    ("test", "How do I bake chocolate chip cookies?"),
    ("holdout", "How much is the late payment fee?"),
    ("holdout", "How many books can I borrow from the library at once?"),
    ("holdout", "What is the name of the student council president?"),
    ("holdout", "Is there a swimming pool on campus?"),
]


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def main() -> None:
    pages = {(p["document"], p["page"]): normalise(p["text"]) for p in extract_pages(config.RAW_DIR)}
    records = []
    for split, question, relevant, evidence, facts in ANSWERABLE:
        if evidence not in pages[relevant[0]]:
            raise SystemExit(f"Evidence not found for: {question}")
        records.append({"split": split, "question": question, "answerable": True,
                        "relevant": [list(r) for r in relevant], "evidence": evidence, "facts": facts})
    for split, question in UNANSWERABLE:
        records.append({"split": split, "question": question, "answerable": False,
                        "relevant": [], "evidence": None, "facts": []})
    for number, record in enumerate(records, start=1):
        record["id"] = f"q{number:02d}"

    path = config.EVAL_DIR / "questions.json"
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(ANSWERABLE)} answerable and {len(UNANSWERABLE)} unanswerable questions saved")


if __name__ == "__main__":
    main()
