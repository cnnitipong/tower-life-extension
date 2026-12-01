"""Insert web/data.js into web/template.html to produce the self-contained web/index.html."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(HERE, "template.html")).read()
d = open(os.path.join(HERE, "data.js")).read()
open(os.path.join(HERE, "index.html"), "w").write(t.replace("<script>/*DATA*/</script>", "<script>" + d + "</script>"))
print("index.html written")
