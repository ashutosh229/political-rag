from urllib.robotparser import RobotFileParser

rp = RobotFileParser()
rp.set_url("https://indore.nic.in/robots.txt")
rp.read()
if not rp.can_fetch("*", "https://indore.nic.in"):
    print("🚫 Scraping not allowed for this site.")
