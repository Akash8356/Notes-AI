import os

def check_model_structure():
    pegasus_path = r"G:\Python-AI-Projects\Notes-AI\models\pegasus-large"
    flan_path = r"G:\Python-AI-Projects\Notes-AI\models\flan-t5-large"
    
    print("Checking Pegasus model directory:")
    if os.path.exists(pegasus_path):
        for root, dirs, files in os.walk(pegasus_path):
            level = root.replace(pegasus_path, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f'{indent}{os.path.basename(root)}/')
            subindent = ' ' * 2 * (level + 1)
            for file in files:
                print(f'{subindent}{file}')
    else:
        print("Pegasus path does not exist")
    
    print("\nChecking FLAN-T5 model directory:")
    if os.path.exists(flan_path):
        for root, dirs, files in os.walk(flan_path):
            level = root.replace(flan_path, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f'{indent}{os.path.basename(root)}/')
            subindent = ' ' * 2 * (level + 1)
            for file in files:
                print(f'{subindent}{file}')
    else:
        print("FLAN-T5 path does not exist")

if __name__ == "__main__":
    check_model_structure()