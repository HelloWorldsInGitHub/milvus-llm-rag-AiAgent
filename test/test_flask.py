import sys
print(f"Python版本: {sys.version}")
print(f"Python路径: {sys.path}")

try:
    import flask
    print(f"Flask版本: {flask.__version__}")
    print("Flask导入成功!")
except ImportError as e:
    print(f"Flask导入失败: {e}")
