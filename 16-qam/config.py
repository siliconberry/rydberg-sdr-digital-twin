# ~/playground/monitoring/scripts/config.py
INFLUX_URL = "http://localhost:8080"
INFLUX_TOKEN = "HgmuflkIf_7R8tggKYuBa1oBQcSmBIIwgYFTF56UsGS9kBGHAmAWfjjeKBirGQ_RZBoMP2tzBX6lMP-1A3Nt5g=="
INFLUX_ORG = "rajberry_org"
NEO4J_URI = "bolt://localhost:8088"
NEO4J_AUTH = ("neo4j", "r2jberry")
DATA_DIR = "../data" # Points to your new data folder


# ~/playground/monitoring/scripts/config.py

MISSION_REGISTRY = [
    # --- HF/VHF Bands ---
    {"name": "CB_Radio", "start": 26.9e6, "end": 27.4e6, "cmd": ["rtl_fm", "-M", "am", "-f"]},
    {"name": "FM_Broadcast", "start": 88e6, "end": 108e6, "cmd": ["rtl_fm", "-M", "wfm", "-f"]},
    {"name": "Aviation_Airband", "start": 108e6, "end": 137e6, "cmd": ["acarsdec", "-r", "0"]},
    {"name": "Amateur_HAM_2m", "start": 144e6, "end": 148e6, "cmd": ["direwolf", "-c", "station.conf", "-"]},
    {"name": "Marine_AIS", "start": 156e6, "end": 162e6, "cmd": ["aisdecoder", "-h"]},
    {"name": "NOAA_Weather", "start": 162.4e6, "end": 162.55e6, "cmd": ["noaa-apt", "--stdin"]},

    # --- UHF Bands ---
    {"name": "PMR_UHF", "start": 400e6, "end": 470e6, "cmd": ["rtl_fm", "-M", "nfm", "-f"]},
    {"name": "ISM_Band_433", "start": 433e6, "end": 434e6, "cmd": ["rtl_433", "-R", "0", "-r", "-"]},
    {"name": "ADS_B", "start": 1090e6, "end": 1091e6, "cmd": ["dump1090", "--raw", "--stdin"]},
    {"name": "ISM_Band_915", "start": 902e6, "end": 928e6, "cmd": ["rtl_433", "-R", "0", "-r", "-"]},

    # --- Satellite/GNSS Bands ---
    {"name": "GNSS_GPS", "start": 1575e6, "end": 1576e6, "cmd": ["gps-sdr-sim", "-e", "brdc.nav"]},
]
