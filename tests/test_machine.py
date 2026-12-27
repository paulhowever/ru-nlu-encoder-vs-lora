from runlu.machine import parse_cpu, parse_gpu


def test_the_card_and_its_driver_are_read():
    assert parse_gpu("Tesla T4, 580.82.07, 15360 MiB\n") == {
        "gpu": "Tesla T4",
        "driver": "580.82.07",
        "gpu_memory_mib": 15360,
    }
    assert parse_gpu("") == {}


def test_the_processor_is_read_from_cpuinfo():
    text = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.00GHz\nprocessor\t: 1\n"
    assert parse_cpu(text) == "Intel(R) Xeon(R) CPU @ 2.00GHz"
    assert parse_cpu("") is None
