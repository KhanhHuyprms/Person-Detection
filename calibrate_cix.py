# ---------------------------------------------------------------------
# Auto-calibrate CIX model against ONNX reference
# ---------------------------------------------------------------------
import cv2
import numpy as np
import onnxruntime as ort
from utils.image_process import preprocess_image_centerface
from utils.face_postprocess import postprocess
from utils.NOE_Engine import EngineInfer
import argparse

def find_best_calibration(onnx_path, cix_path, image_path, num_trials=20):
    """Find best calibration factors by grid search"""
    
    frame = cv2.imread(image_path)
    h, w = frame.shape[:2]
    
    # Get ONNX reference
    print("Running ONNX inference...")
    input_data, det_scale = preprocess_image_centerface(frame)
    
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]
    onnx_outputs = session.run(output_names, {input_name: input_data})
    
    heatmap_onnx = onnx_outputs[0]
    scale_onnx = onnx_outputs[1]
    offset_onnx = onnx_outputs[2]
    lms_onnx = onnx_outputs[3]
    
    # Get CIX output
    print("Running CIX inference...")
    model = EngineInfer(cix_path)
    cix_outputs = model.forward([input_data])
    model.clean()
    
    heatmap_cix = np.reshape(cix_outputs[0], (1, 1, 160, 160))
    scale_cix = np.reshape(cix_outputs[1], (1, 2, 160, 160))
    offset_cix = np.reshape(cix_outputs[2], (1, 2, 160, 160))
    lms_cix = np.reshape(cix_outputs[3], (1, 10, 160, 160))
    
    # Calculate optimal calibration factors
    print("\n" + "="*70)
    print("CALCULATING OPTIMAL CALIBRATION FACTORS")
    print("="*70)
    
    # Method 1: Based on max values
    heat_cal_max = heatmap_onnx.max() / (heatmap_cix.max() + 1e-7)
    scale_cal_max = scale_onnx.max() / (scale_cix.max() + 1e-7)
    offset_cal_max = offset_onnx.max() / (offset_cix.max() + 1e-7)
    
    # Method 2: Based on mean of non-zero values
    heat_mask = heatmap_cix > 0.01
    heat_cal_mean = (heatmap_onnx[heat_mask].mean() / 
                     (heatmap_cix[heat_mask].mean() + 1e-7) if heat_mask.any() else heat_cal_max)
    
    scale_cal_mean = scale_onnx.mean() / (scale_cix.mean() + 1e-7)
    offset_cal_mean = offset_onnx.mean() / (offset_cix.mean() + 1e-7)
    
    # Method 3: Based on percentile
    heat_cal_p95 = np.percentile(heatmap_onnx, 95) / (np.percentile(heatmap_cix, 95) + 1e-7)
    scale_cal_p95 = np.percentile(scale_onnx, 95) / (np.percentile(scale_cix, 95) + 1e-7)
    offset_cal_p95 = np.percentile(offset_onnx, 95) / (np.percentile(offset_cix, 95) + 1e-7)
    
    print(f"\nHEATMAP Calibration:")
    print(f"  Max-based:        {heat_cal_max:.4f}")
    print(f"  Mean-based:       {heat_cal_mean:.4f}")
    print(f"  95%-ile based:    {heat_cal_p95:.4f}")
    print(f"  Recommended:      {heat_cal_mean:.4f}")
    
    print(f"\nSCALE Calibration:")
    print(f"  Max-based:        {scale_cal_max:.4f}")
    print(f"  Mean-based:       {scale_cal_mean:.4f}")
    print(f"  95%-ile based:    {scale_cal_p95:.4f}")
    print(f"  Recommended:      {scale_cal_mean:.4f}")
    
    print(f"\nOFFSET Calibration:")
    print(f"  Max-based:        {offset_cal_max:.4f}")
    print(f"  Mean-based:       {offset_cal_mean:.4f}")
    print(f"  95%-ile based:    {offset_cal_p95:.4f}")
    print(f"  Recommended:      {offset_cal_mean:.4f}")
    
    # Test with recommended values
    print("\n" + "="*70)
    print("TESTING WITH RECOMMENDED CALIBRATION")
    print("="*70)
    
    img_h_new = int(np.ceil(h / 32) * 32)
    img_w_new = int(np.ceil(w / 32) * 32)
    scale_h = img_h_new / h
    scale_w = img_w_new / w
    
    # ONNX detections
    dets_onnx, lms_pts_onnx = postprocess(
        heatmap_onnx, lms_onnx, offset_onnx, scale_onnx,
        0.2, img_h_new, img_w_new, scale_h, scale_w, det_scale
    )
    
    # CIX with calibration
    heatmap_cal = np.clip(heatmap_cix * heat_cal_mean, 0, 1)
    scale_cal = scale_cix * scale_cal_mean
    offset_cal = offset_cix * offset_cal_mean
    
    dets_cix, lms_pts_cix = postprocess(
        heatmap_cal, lms_cix, offset_cal, scale_cal,
        0.2, img_h_new, img_w_new, scale_h, scale_w, det_scale
    )
    
    print(f"\nONNX: {len(dets_onnx)} faces")
    for i, det in enumerate(dets_onnx[:3]):
        print(f"  Face {i+1}: conf={det[4]:.3f}, bbox=[{det[0]:.1f}, {det[1]:.1f}, {det[2]:.1f}, {det[3]:.1f}]")
    
    print(f"\nCIX (calibrated): {len(dets_cix)} faces")
    for i, det in enumerate(dets_cix[:3]):
        print(f"  Face {i+1}: conf={det[4]:.3f}, bbox=[{det[0]:.1f}, {det[1]:.1f}, {det[2]:.1f}, {det[3]:.1f}]")
    
    # Compare landmarks if faces detected
    if len(dets_onnx) > 0 and len(dets_cix) > 0:
        print(f"\nLANDMARKS Comparison (First face):")
        lm_onnx = lms_pts_onnx[0]
        lm_cix = lms_pts_cix[0]
        
        landmark_names = ['Left Eye', 'Right Eye', 'Nose', 'Left Mouth', 'Right Mouth']
        total_error = 0
        for i, name in enumerate(landmark_names):
            x_onnx, y_onnx = lm_onnx[i*2], lm_onnx[i*2+1]
            x_cix, y_cix = lm_cix[i*2], lm_cix[i*2+1]
            error = np.sqrt((x_onnx - x_cix)**2 + (y_onnx - y_cix)**2)
            total_error += error
            print(f"  {name:12s}: ONNX=({x_onnx:.1f},{y_onnx:.1f}) CIX=({x_cix:.1f},{y_cix:.1f}) Error={error:.1f}px")
        
        avg_error = total_error / 5
        print(f"\n  Average landmark error: {avg_error:.2f} pixels")
    
    # Output final recommendations
    print("\n" + "="*70)
    print("FINAL RECOMMENDATIONS FOR test_cix.py")
    print("="*70)
    print(f"\nRun with these parameters:")
    print(f"python test_cix.py \\")
    print(f"    --calibration_factor {heat_cal_mean:.2f} \\")
    print(f"    --scale_calibration {scale_cal_mean:.2f} \\")
    print(f"    --offset_calibration {offset_cal_mean:.2f} \\")
    print(f"    --show_landmarks")
    
    return heat_cal_mean, scale_cal_mean, offset_cal_mean

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Auto-calibrate CIX model')
    parser.add_argument('--onnx', required=True, help='Path to ONNX model')
    parser.add_argument('--cix', required=True, help='Path to CIX model')
    parser.add_argument('--image', required=True, help='Path to test image')
    
    args = parser.parse_args()
    
    find_best_calibration(args.onnx, args.cix, args.image)