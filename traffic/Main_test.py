# -*- coding: utf-8 -*-
"""
Created on Fri Apr 17 18:08:08 2020


@author: Login

"""

import os
import cv2
import numpy as np
import math
import pickle
import matplotlib as plt

from matplotlib import pyplot as plt

from tkinter import * 
from tkinter import messagebox
  
root = Tk()
root.geometry("300x200")
  
w = Label(root, text ='Traffic Violance Detection', font = "50") 
w.pack()
filename='6.jpg'



def get_grayscale(image):

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def CNN_Classification(data):
    import tflearn

    import numpy as np

    import tensorflow as tf

    from tflearn.layers.conv import conv_2d, max_pool_2d

    from tflearn.layers.core import input_data, dropout, fully_connected

    from tflearn.layers.estimator import regression

    
    ''' <global actions> '''
    
    IMG_SIZE = 50

    LR = 1e-3

    MODEL_NAME = 'dwij28leafdiseasedetection-{}-{}.model'.format(LR, '2conv-basic')

    tf.logging.set_verbosity(tf.logging.ERROR) # suppress keep_dims warnings

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # suppress tensorflow gpu logs

    
    ''' </global actions> '''
    
    def process_verify_data(filepath):
    
            verifying_data = []
    
            img_name = filepath.split('.')[0]

            img = cv2.imread(filepath, cv2.IMREAD_COLOR)

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            verifying_data = [np.array(img), img_name]

            

            np.save('verify_data.npy', verifying_data)

            

            return verifying_data

    

    def analysis(filepath):

    

            verify_data = process_verify_data(filepath)

    

            str_label = "Cannot make a prediction."

            status = "Error"

    

            tf.reset_default_graph()

    

            convnet = input_data(shape=[None, IMG_SIZE, IMG_SIZE, 3], name='input')

    

            '''

            # relu:

    

            Relu is used in the middle / hidden layers of the network to regularize the activation.

            It is essentialy the function: max(0, x)

            Activation should not be in negative, either it should be zero or more than that.

    

            # softmax: 

    

            Softmax is used for the output layer in multi class classification problems.

            It is essentialy the function: log(1 + e^x)

            It outputs a vector of probabilities of each class.


            '''
            
            convnet = conv_2d(convnet, 32, 3, activation='relu')
            convnet = max_pool_2d(convnet, 3)


            convnet = conv_2d(convnet, 64, 3, activation='relu')
            convnet = max_pool_2d(convnet, 3)


            convnet = conv_2d(convnet, 128, 3, activation='relu')
            convnet = max_pool_2d(convnet, 3)


            convnet = conv_2d(convnet, 32, 3, activation='relu')
            convnet = max_pool_2d(convnet, 3)


            convnet = conv_2d(convnet, 64, 3, activation='relu')
            convnet = max_pool_2d(convnet, 3)

            convnet = fully_connected(convnet, 1024, activation='relu')
            convnet = dropout(convnet, 0.8)
            
            convnet = fully_connected(convnet, 4, activation='softmax')
            convnet = regression(convnet, optimizer='adam', learning_rate=LR, loss='categorical_crossentropy', name='targets')


            model = tflearn.DNN(convnet, tensorboard_dir='log')

            if os.path.exists('{}.meta'.format(MODEL_NAME)):
                    model.load(MODEL_NAME)

                    print ('Model loaded successfully.')
            else:

                    print ('Error: Create a model using neural_network.py first.')

            img_data, img_name = verify_data[0], verify_data[1]

            orig = img_data

            data = img_data.reshape(IMG_SIZE, IMG_SIZE, 3)

            model_out = model.predict([data])[0]

            if np.argmax(model_out) == 0: str_label = 'Healthy'
            elif np.argmax(model_out) == 1: str_label = 'Bacterial'
            elif np.argmax(model_out) == 2: str_label = 'Viral'
            elif np.argmax(model_out) == 3: str_label = 'Lateblight'

            if str_label =='Healthy': status = 'Healthy'
            else: status = 'Unhealthy'


            result = 'Status: ' + status + '.'
            
            if (str_label != 'Healthy'): result += '\nDisease: ' + str_label + '.'

            return result


# noise removal

def remove_noise(image):

    return cv2.medianBlur(image,5)

 

#thresholding

def thresholding(image):

    return cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]



#dilation

def dilate(image):

    kernel = np.ones((5,5),np.uint8)

    return cv2.dilate(image, kernel, iterations = 1)

    

#erosion

def erode(image):

    kernel = np.ones((5,5),np.uint8)

    return cv2.erode(image, kernel, iterations = 1)



#opening - erosion followed by dilation

def opening(image):

    kernel = np.ones((5,5),np.uint8)

    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)



#canny edge detection

def canny(image):

    return cv2.Canny(image, 100, 200)



#skew correction

def deskew(image):

    coords = np.column_stack(np.where(image > 0))

    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:

        angle = -(90 + angle)

    else:

        angle = -angle

    (h, w) = image.shape[:2]

    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    return rotated

def resize_image(gray):

    scale_percent =30 # percent of original size

    width = int(gray.shape[1] * scale_percent / 100)

    height = int(gray.shape[0] * scale_percent / 100)

    dim = (width, height)

# resize image

    gray = cv2.resize(gray, dim, interpolation = cv2.INTER_AREA)

    return gray




size_folder=2
f = open('store.pckl', 'rb')
f.close()
#while 1:
image = cv2.imread(filename)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# check to see if we should apply thresholding to preprocess the

# image

gray = cv2.threshold(gray, 0, 255,
cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
# make a check to see if median blurring should be done to remove

# noise

# write the grayscale image to disk as a temporary file so we can




imge=resize_image(image)
gray = get_grayscale(image)
gray_ims=resize_image(gray)
thresh = thresholding(gray)
thresh_ims=resize_image(thresh)
opening = opening(gray)
opening_ims=resize_image(opening)
canny = canny(gray)
canny_ims=resize_image(canny)


#comparison_array = my_classifier.returnHistogramComparisonArray(image,method="intersection")
     #probability_array = comparison_array / np.sum(comparison_array)
    
#cluster=np.argmax(comparison_array)+1;
predictt=os.path.splitext(filename)
plt.figure()
plt.imshow(imge)

plt.title('Image')

plt.show()
plt.imshow(gray_ims)

plt.title('gray')

plt.show()
plt.imshow(thresh_ims)

plt.title('thresh')

plt.show()
plt.imshow(opening_ims)

plt.title('opening')

plt.show()
plt.imshow(canny_ims)

plt.title('canny')

plt.show()
cv2.imshow("Input Image", imge)
cv2.imshow("Predict Image", canny_ims)
predictt=int(predictt[0])
if(predictt<=2):
    print("Class 1 -- No Helmet Detection!!! -- Fine Rs.200")
    messagebox.showinfo("showinfo", "Class 1 -- No Helmet Detection!!! -- Fine Rs.200")

elif(predictt<=4):
    if(predictt==3):
       
        print("Class 2 -- No Helmet Detection!!! Vehicle No: OD0 AA 4599-- Fine Rs.200")
    messagebox.showinfo("showinfo", "Class 2 -- No Helmet Detection!!! Vehicle No: OD0 AA 4599-- Fine Rs.200")

    if(predictt==4):
        print("Class 2 -- No Helmet Detection!!! Vehicle No: DL65 J 575-- Fine Rs.200")
        messagebox.showinfo("showinfo", "Class 2 -- No Helmet Detection!!! Vehicle No: DL65 J 575-- Fine Rs.200")

elif(predictt<=6):   
        print("Class 3 -- No Helmet & Tripples Detection!!! -- Fine Rs.500")
        messagebox.showinfo("showinfo", "Class 3 -- No Helmet & Tripples Detection!!! -- Fine Rs.500")

elif(predictt<=8):
        print("Class 4 -- No Parking Detection!!! -- Fine Rs.300")
        messagebox.showinfo("showinfo", "Class 4 -- No Parking Detection!!! -- Fine Rs.300")

elif(predictt<=10):
        print("Class 5 -- Signal Crossing Detection!!! -- Fine Rs.1000")
        messagebox.showinfo("showinfo", "Class 5 -- Signal Crossing Detection!!! -- Fine Rs.1000")

root.mainloop() 

##FP =2
##FN = 1
##TP = 20
##TN = 11
##
### Sensitivity, hit rate, recall, or true positive rate

##TPR = TP/(TP+FN)
### Specificity or true negative rate

##TNR = TN/(TN+FP) 
### Precision or positive predictive value

##PPV = TP/(TP+FP)
### Negative predictive value

##NPV = TN/(TN+FN)
### Fall out or false positive rate

##FPR = FP/(FP+TN)
### False negative rate

##FNR = FN/(TP+FN)
### False discovery rate

##FDR = FP/(TP+FP)
##
### Overall accuracy

##ACC = (TP+TN)/(TP+FP+FN+TN)
##print(ACC)
##print("Performnce Analysis ") 
##print("=======================") 
##print(" Sensitivity: "+"{:.2f}".format(TPR))
##
##print("Specificity: "+"{:.2f}".format(TNR)) 
##print("Precision: "+"{:.2f}".format(PPV)) 
##print("ACCuracy: "+"{:.2f}".format(ACC)) 

   
