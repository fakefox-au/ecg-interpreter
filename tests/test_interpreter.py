import allure
import pytest

from ecg_interpreter.ecg.interpreter import interpret_ecg
from ecg_interpreter.models.ecg_data import Rhythm, STSegment
from ecg_interpreter.models.interpretation import Diagnosis, Interpretation, Urgency


@allure.epic("Unit-тесты учебного проекта ЭКГ")
@allure.feature("Интерпретация измерения ЭКГ")
class TestInterpretEcg:
    @pytest.mark.parametrize(
        ("reading_fixture", "expected_interpretation"),
        [
            pytest.param(
                "normal_reading",
                Interpretation(Diagnosis.NORMAL, Urgency.NONE),
                id="normal-reading",
            ),
            pytest.param(
                "bradycardia_reading",
                Interpretation(Diagnosis.BRADYCARDIA, Urgency.PLANNED),
                id="bradycardia-reading",
            ),
            pytest.param(
                "tachycardia_reading",
                Interpretation(Diagnosis.TACHYCARDIA, Urgency.PLANNED),
                id="tachycardia-reading",
            ),
            pytest.param(
                "arrhythmia_reading",
                Interpretation(Diagnosis.ARRHYTHMIA, Urgency.PLANNED),
                id="arrhythmia-reading",
            ),
            pytest.param(
                "ischemia_reading",
                Interpretation(Diagnosis.ISCHEMIA, Urgency.PLANNED),
                id="ischemia-reading",
            ),
            pytest.param(
                "suspected_infarction_reading",
                Interpretation(Diagnosis.SUSPECTED_INFARCTION, Urgency.URGENT),
                id="suspected-infarction-reading",
            ),
            pytest.param(
                "infarction_reading",
                Interpretation(Diagnosis.INFARCTION, Urgency.URGENT),
                id="infarction-reading",
            ),
            pytest.param(
                "previous_infarction_reading",
                Interpretation(Diagnosis.PREVIOUS_INFARCTION, Urgency.PLANNED),
                id="previous-infarction-reading",
            ),
        ],
    )
    @allure.story("Позитивные сценарии: каждое правило таблицы решений")
    @allure.severity(allure.severity_level.CRITICAL)
    @allure.title("interpret_ecg: правило для фикстуры {reading_fixture}")
    def test_interpret_ecg_returns_expected_interpretation(
        self,
        request: pytest.FixtureRequest,
        reading_fixture: str,
        expected_interpretation: Interpretation,
    ) -> None:
        reading = request.getfixturevalue(reading_fixture)

        with allure.step(f"Интерпретируем измерение из фикстуры {reading_fixture}"):
            result = interpret_ecg(reading)

        assert result == expected_interpretation, (
            f"Для фикстуры {reading_fixture!r} ожидалась интерпретация "
            f"{expected_interpretation}, получена {result}"
        )

    @allure.story("Приоритеты правил")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_interpret_ecg_elevation_with_q_wave_and_irregular_rhythm_returns_infarction(
        self,
        make_reading,
    ) -> None:
        # Инфаркт приоритетнее аритмии: элевация + Q + нерегулярный ритм
        reading = make_reading(
            heart_rate=75.0,
            rhythm=Rhythm.IRREGULAR,
            st_segment=STSegment.ELEVATION,
            q_wave=True,
        )

        with allure.step("Интерпретируем измерение с тремя одновременными отклонениями"):
            result = interpret_ecg(reading)

        expected = Interpretation(Diagnosis.INFARCTION, Urgency.URGENT)
        assert result == expected, (
            f"Приоритет правила инфаркта должен быть выше аритмии: ожидался "
            f"{expected}, получен {result}"
        )

    @allure.story("Приоритеты правил")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_interpret_ecg_depression_with_q_wave_and_irregular_rhythm_returns_ischemia(
        self,
        make_reading,
    ) -> None:
        # Ишемия приоритетнее аритмии и перенесённого инфаркта
        reading = make_reading(
            heart_rate=75.0,
            rhythm=Rhythm.IRREGULAR,
            st_segment=STSegment.DEPRESSION,
            q_wave=True,
        )

        with allure.step("Интерпретируем измерение с депрессией, Q и аритмией"):
            result = interpret_ecg(reading)

        expected = Interpretation(Diagnosis.ISCHEMIA, Urgency.PLANNED)
        assert result == expected, (
            f"Приоритет правила ишемии должен быть выше аритмии и зубца Q: "
            f"ожидался {expected}, получен {result}"
        )

    @allure.story("Приоритеты правил")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_interpret_ecg_irregular_rhythm_with_q_wave_returns_arrhythmia(
        self,
        make_reading,
    ) -> None:
        # Аритмия приоритетнее перенесённого инфаркта
        reading = make_reading(
            heart_rate=75.0,
            rhythm=Rhythm.IRREGULAR,
            q_wave=True,
        )

        with allure.step("Интерпретируем измерение с аритмией и зубцом Q"):
            result = interpret_ecg(reading)

        expected = Interpretation(Diagnosis.ARRHYTHMIA, Urgency.PLANNED)
        assert result == expected, (
            f"Приоритет правила аритмии должен быть выше зубца Q: "
            f"ожидался {expected}, получен {result}"
        )

    @pytest.mark.parametrize(
        "invalid_heart_rate",
        [
            pytest.param(None, id="none"),
            pytest.param(-10.0, id="negative"),
            pytest.param(500.0, id="above-maximum"),
            pytest.param(float("nan"), id="nan"),
        ],
    )
    @allure.story("Особенность реализации: анализ ЧСС не вызывается")
    @allure.severity(allure.severity_level.NORMAL)
    def test_interpret_ecg_with_elevation_skips_heart_rate_analysis(
        self,
        make_reading,
        invalid_heart_rate,
    ) -> None:
        # При элевации ST результат возвращается до вызова analyze_heart_rate
        reading = make_reading(
            heart_rate=invalid_heart_rate,
            st_segment=STSegment.ELEVATION,
        )

        with allure.step("Интерпретируем измерение с элевацией и некорректной ЧСС"):
            result = interpret_ecg(reading)

        expected = Interpretation(Diagnosis.SUSPECTED_INFARCTION, Urgency.URGENT)
        assert result == expected, (
            f"Элевация ST должна обрабатываться без анализа ЧСС: ожидался "
            f"{expected}, получен {result}"
        )

    @allure.story("Особенность реализации: анализ ЧСС не вызывается")
    @allure.severity(allure.severity_level.NORMAL)
    def test_interpret_ecg_with_q_wave_skips_heart_rate_analysis(
        self,
        make_reading,
    ) -> None:
        # Правило перенесённого инфаркта срабатывает до анализа ЧСС
        reading = make_reading(heart_rate=-5.0, q_wave=True)

        with allure.step("Интерпретируем измерение с зубцом Q и отрицательной ЧСС"):
            result = interpret_ecg(reading)

        expected = Interpretation(Diagnosis.PREVIOUS_INFARCTION, Urgency.PLANNED)
        assert result == expected, (
            f"Зубец Q должен обрабатываться без анализа ЧСС: ожидался "
            f"{expected}, получен {result}"
        )

    @allure.story("Негативный сценарий: вместо измерения передан None")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_interpret_ecg_none_data_raises_value_error(self) -> None:
        with allure.step("Проверяем исключение для None вместо ECGData"), \
             pytest.raises(ValueError, match="Данные ЭКГ не могут быть пустыми"):
            interpret_ecg(None)

    @pytest.mark.parametrize(
        ("invalid_heart_rate", "expected_message"),
        [
            pytest.param(
                -1.0,
                "Значение ЧСС не может быть отрицательным",
                id="negative-heart-rate",
            ),
            pytest.param(
                400.0,
                "Значение ЧСС физиологически невозможно",
                id="heart-rate-above-300",
            ),
        ],
    )
    @allure.story("Негативные сценарии: некорректная ЧСС на ветке анализа")
    @allure.severity(allure.severity_level.NORMAL)
    def test_interpret_ecg_invalid_heart_rate_raises_value_error(
        self,
        make_reading,
        invalid_heart_rate: float,
        expected_message: str,
    ) -> None:
        # Некорректная ЧСС обрабатывается, когда управление доходит до analyze_heart_rate
        reading = make_reading(heart_rate=invalid_heart_rate)

        with allure.step("Проверяем исключение для некорректной ЧСС"), \
             pytest.raises(ValueError, match=expected_message):
            interpret_ecg(reading)
