@echo off
echo 正在设置毕设环境...
python -m venv venv
call venv\Scripts\activate
pip install -r requirements.txt
echo 环境设置完成！
echo 激活环境: venv\Scripts\activate
pause