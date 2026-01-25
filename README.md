# Sign Language Recognition System

A complete integrated system for real-time sign language recognition using deep learning and computer vision.

## 🚀 Features

- **Real-time Recognition**: Live webcam-based sign language recognition
- **Model Training**: Integrated training pipeline with progress tracking
- **Data Preprocessing**: Automated data augmentation and normalization
- **Video Processing**: Convert video datasets to frames for training
- **Web Interface**: Beautiful, responsive web UI for easy interaction
- **API Backend**: RESTful API for model inference and training
- **Multi-class Support**: Supports multiple sign language classes

## 📁 Project Structure

```
sign_lang/
├── app.py                          # Main Flask backend server
├── train.py                        # Model training script
├── test.py                         # Model testing script
├── data_preprocess.py              # Data preprocessing and augmentation
├── video_to_frames.py              # Video to frames conversion
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── dataset_split/                  # Training/validation split
│   ├── train/                      # Training data
│   └── val/                        # Validation data
├── framedata/                      # Original structured frames
├── framedata_flattened/            # Processed flattened data
├── predict/                        # Test images for prediction
├── video_data/                     # Original video dataset
└── Sign language frontend/         # Web interface
    ├── index.html                  # Main application page
    ├── app.js                      # Frontend JavaScript
    ├── style.css                   # Styling
    └── dashboard.html              # Dashboard page
```

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, for faster training)
- Webcam for real-time recognition

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd sign_lang
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your dataset**
   - Place your video dataset in the `video_data/` directory
   - Organize videos by class: `video_data/Class1/video1.mp4`
   - Or place pre-processed frames in `framedata/` directory

## 🎯 Usage

### Quick Start

1. **Start the backend server**
   ```bash
   python app.py
   ```

2. **Open your browser**
   - Navigate to `http://localhost:5000`
   - The web interface will automatically load

3. **Use the system**
   - Click "Let's Begin" to start sign language recognition
   - Allow camera access when prompted
   - Click "Start Recognition" for real-time sign language recognition

### Step-by-Step Workflow

#### 1. Video to Frames Conversion (if needed)
If you have video data, convert it to frames first:
```bash
python video_to_frames.py --input video_data --output framedata --frame-rate 1 --max-frames 100
```

#### 2. Data Preprocessing (if needed)
Preprocess and augment the frames:
```bash
python data_preprocess.py
```

#### 3. Automatic Training
The system automatically trains the model when needed:
```bash
python auto_train.py
```

#### 4. Real-time Recognition
Use the web interface for live recognition.

## 🌐 Web Interface

The web interface provides:

- **Dashboard**: Beautiful landing page with system introduction
- **Real-time Recognition**: Live webcam feed with instant predictions
- **System Status**: Monitor backend connectivity and model status
- **Responsive Design**: Works on desktop and mobile devices
- **Fullscreen Mode**: Immersive recognition experience
- **Easy Navigation**: Simple two-page interface

### API Endpoints

- `GET /api/status` - Get system status
- `GET /api/classes` - Get available classes
- `POST /api/predict` - Predict sign from image
- `POST /api/train` - Start model training
- `GET /api/training-progress` - Get training progress
- `POST /api/test` - Run model testing
- `POST /api/preprocess` - Run data preprocessing

## 🧠 Model Architecture

The system uses a ResNet-18 architecture with:
- Pre-trained ImageNet weights
- Custom final layer for sign language classes
- Data augmentation (rotation, flip, color jitter)
- Batch normalization and dropout for regularization

## 📊 Performance

- **Training**: ~120 epochs with early stopping
- **Inference**: Real-time (2 FPS) with webcam
- **Accuracy**: Varies by dataset size and quality
- **Memory**: ~2GB RAM, ~1GB VRAM (with GPU)

## 🔧 Configuration

### Training Parameters
- Batch size: 64
- Learning rate: 0.001
- Epochs: 120
- Image size: 128x128
- Optimizer: Adam with weight decay

### Data Augmentation
- Random horizontal flip
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation)
- Random shift (±10 pixels)

## 🐛 Troubleshooting

### Common Issues

1. **CUDA out of memory**
   - Reduce batch size in `train.py`
   - Use CPU training: `device = torch.device('cpu')`

2. **Webcam not working**
   - Check browser permissions
   - Try different browsers (Chrome recommended)

3. **Model not loading**
   - Ensure `best_model.pth` exists
   - Check class names match training data

4. **Backend connection failed**
   - Verify Flask server is running
   - Check port 5000 is available
   - Disable firewall if needed

### Debug Mode

Run with debug logging:
```bash
python app.py --debug
```

## 📈 Monitoring

- Training progress is logged to console
- Model performance metrics are displayed
- System status is shown in web interface
- Error messages are logged with timestamps

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PyTorch team for the deep learning framework
- OpenCV for computer vision capabilities
- Flask for the web framework
- The sign language community for datasets and feedback

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the documentation

---

**Happy Sign Language Recognition! 🤟** 