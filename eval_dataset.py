eval_cases = [
    # Первый словарь: вопрос о времени
    {
        "id": "backup_time",
        "question": "Когда создаётся резервная копия?",
        "answerable": True,
        "evidence": [
            {
                "source": "training.txt",
                "anchor": "резервная копия создается ежедневно в 23:00",
            }
        ],
        "expected_answer": "Ежедневно в 23:00.",
    },

    # Второй словарь: вопрос об ответственном
    {
        "id": "backup_owner",
        "question": "Кто отвечает за бэкапы?",
        "answerable": True,
        "evidence": [
            {
                "source": "training.txt",
                "anchor": "Ответственный — администратор ERP.",
            }
        ],
        "expected_answer": "Администратор ERP.",
    },

    # Третий словарь: ответа в базе нет
    {
        "id": "backup_region",
        "question": "В каком облачном регионе хранятся резервные копии?",
        "answerable": False,
        "evidence": [],
        "expected_answer": None,
    },

    # Четвёртый словарь: вопрос о сроке хранения
    {
        "id": "backup_retention",
        "question": "Сколько дней хранятся резервные копии?",
        "answerable": True,
        "evidence": [
            {
                "source": "training.txt",
                "anchor": "Копии хранятся 14 дней.",
            }
        ],
        "expected_answer": "14 дней",
    },

    {
        "id": "backup_encryption",
        "question": "Каким алгоритмом шифруются резервные копии?",
        "answerable": False,
        "evidence": [],
        "expected_answer": None,
    }
]