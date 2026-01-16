STEP-1 Create folder structure:

                            mkdir data, model
                            
                            ni train.py, predict.py, requirements.txt, README.md
STEP-2 create env and activate it:

                            python -m venv venv
                            
                            venv\Scripts\activate
STEP-3install lib and save in req.txt file:

                        pip install tensorflow==2.13.0 numpy==1.24.3 pickle-mixin==1.0.2
                        
                                                or
                                                
                        pip install -r requirements.txt
STEP-4 Creating Files:

                1.  file data/data.txt 
                
                2.	file text_tokenizer.py
                
                3.  file sequence_demo.py
                
                4.  file padding_demo.py  
Running Process:

            pip install tensorflow==2.13.0 numpy==1.24.3 pickle-mixin==1.0.2
            
            python text_tokenizer.py
            
            python sequence_demo.py
            
            python padding_demo.py 
            
            python train.py
            
            python predict.py               
