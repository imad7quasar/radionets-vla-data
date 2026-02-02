"""
Generate a PDF explanation of the RadioNets-VLA project.
Uses reportlab to create a professional PDF document.
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Preformatted
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib import colors
from datetime import datetime

# Create PDF document
pdf_path = "RadioNets_VLA_Project_Explanation.pdf"
doc = SimpleDocTemplate(pdf_path, pagesize=letter,
                        rightMargin=0.75*inch, leftMargin=0.75*inch,
                        topMargin=0.75*inch, bottomMargin=0.75*inch)

# Container for PDF elements
elements = []

# Define custom styles
styles = getSampleStyleSheet()
title_style = ParagraphStyle(
    'CustomTitle',
    parent=styles['Heading1'],
    fontSize=24,
    textColor=colors.HexColor('#1f4788'),
    spaceAfter=30,
    alignment=TA_CENTER,
    fontName='Helvetica-Bold'
)

heading_style = ParagraphStyle(
    'CustomHeading',
    parent=styles['Heading2'],
    fontSize=14,
    textColor=colors.HexColor('#2e5c8a'),
    spaceAfter=12,
    spaceBefore=12,
    fontName='Helvetica-Bold'
)

body_style = ParagraphStyle(
    'CustomBody',
    parent=styles['BodyText'],
    fontSize=11,
    alignment=TA_JUSTIFY,
    spaceAfter=12,
    leading=16
)

code_style = ParagraphStyle(
    'Code',
    parent=styles['Normal'],
    fontName='Courier',
    fontSize=9,
    textColor=colors.HexColor('#333333'),
    backColor=colors.HexColor('#f0f0f0'),
    spaceAfter=12
)

# Title
elements.append(Paragraph("RadioNets-VLA Data Generation Project", title_style))
elements.append(Paragraph(f"<i>A Beginner's Guide to Synthetic Radio Telescope Data</i>", 
                         ParagraphStyle('subtitle', parent=styles['Normal'], 
                                       fontSize=12, alignment=TA_CENTER, 
                                       textColor=colors.HexColor('#666666'))))
elements.append(Spacer(1, 0.3*inch))

# Introduction
elements.append(Paragraph("What Is This Project About?", heading_style))
intro_text = """
This project generates synthetic radio telescope data for training artificial intelligence models. 
Think of it as a <b>data factory</b> that creates fake observations from a radio telescope, specifically 
the Very Large Array (VLA) located in New Mexico.

The project solves a practical problem: AI models need lots of training data, but real radio telescope 
observations are expensive and limited. Our solution? <b>Generate unlimited synthetic data that looks 
realistic to the AI model.</b>
"""
elements.append(Paragraph(intro_text, body_style))
elements.append(Spacer(1, 0.15*inch))

# The Problem & Solution
elements.append(Paragraph("The Problem", heading_style))
problem_text = """
Radio astronomers want to use AI to process telescope data faster. But training AI requires thousands 
of examples. Real VLA data is:
<br/>• Expensive to collect (limited telescope time)
<br/>• Private/restricted (requires proposals and approvals)
<br/>• Limited in diversity (mostly observes known targets)
"""
elements.append(Paragraph(problem_text, body_style))
elements.append(Spacer(1, 0.1*inch))

elements.append(Paragraph("The Solution", heading_style))
solution_text = """
<b>Simulate the physics</b> to create realistic synthetic data:
<br/>1. Create perfect "sky images" (ground truth)
<br/>2. Simulate what the VLA would observe
<br/>3. Add realistic noise and effects
<br/>4. Package as training data
<br/><br/>
The AI trains on these synthetic examples, then works on real data. It's like training pilots in flight 
simulators before flying real planes!
"""
elements.append(Paragraph(solution_text, body_style))
elements.append(Spacer(1, 0.2*inch))

# How It Works
elements.append(PageBreak())
elements.append(Paragraph("How Does It Work? (The 5-Step Pipeline)", heading_style))

pipeline_text = """
Imagine you're simulating what a radio telescope sees. Here are the 5 steps:
"""
elements.append(Paragraph(pipeline_text, body_style))
elements.append(Spacer(1, 0.1*inch))

# Step 1
elements.append(Paragraph("Step 1: Create Perfect Sky Images", ParagraphStyle('step', parent=heading_style, fontSize=12)))
step1_text = """
<b>What happens:</b> We create artificial "radio sources" in the sky—things like stars, galaxies, 
or jets of energy coming from black holes.
<br/><br/>
<b>Real-world analogy:</b> Imagine drawing dots and blobs on a piece of paper to represent stars 
and galaxies as they truly are (perfect, with no telescope blur).
<br/><br/>
<b>Technical detail:</b> We generate 2D images using mathematical functions:
<br/>• Gaussian (circular sources like distant galaxies)
<br/>• Multi-Gaussian (sources with complex structures)
<br/>• Jet-like (elongated sources from black hole outflows)
"""
elements.append(Paragraph(step1_text, body_style))
elements.append(Spacer(1, 0.15*inch))

# Step 2
elements.append(Paragraph("Step 2: Compute What the Telescope 'Sees'", ParagraphStyle('step', parent=heading_style, fontSize=12)))
step2_text = """
<b>What happens:</b> The VLA doesn't photograph the sky directly. Instead, it measures "visibilities"—
complex electrical signals—and records them in the UV plane (a mathematical space).
<br/><br/>
<b>Real-world analogy:</b> Instead of taking a picture, the telescope records intermediate data that's 
mathematically related to the sky.
<br/><br/>
<b>Technical detail:</b> Using Fast Fourier Transform (FFT), we convert the perfect image into 
visibility measurements that represent what 27 antenna pairs would measure.
"""
elements.append(Paragraph(step2_text, body_style))
elements.append(Spacer(1, 0.15*inch))

# Step 3
elements.append(Paragraph("Step 3: Simulate Realistic Noise", ParagraphStyle('step', parent=heading_style, fontSize=12)))
step3_text = """
<b>What happens:</b> Real telescopes are noisy! We add realistic system noise based on the 
radiometer equation—the same physics that affects real VLA observations.
<br/><br/>
<b>Real-world analogy:</b> When you listen to a radio station, you hear static mixed with the signal. 
Telescopes experience similar "static."
<br/><br/>
<b>Technical detail:</b> We add Gaussian noise scaled to match actual VLA sensitivity parameters 
(antenna gain, system temperature, integration time).
"""
elements.append(Paragraph(step3_text, body_style))
elements.append(Spacer(1, 0.15*inch))

# Step 4
elements.append(Paragraph("Step 4: Create 'Dirty' (Blurry) Images", ParagraphStyle('step', parent=heading_style, fontSize=12)))
step4_text = """
<b>What happens:</b> We convert the visibility measurements back into an image using inverse FFT. 
This image is "dirty"—blurry and distorted—because real telescopes can't capture perfect images.
<br/><br/>
<b>Real-world analogy:</b> Like a photo taken through frosted glass, or a picture with your camera 
out of focus.
<br/><br/>
<b>Technical detail:</b> The inverse FFT (+ phase information) reconstructs an approximate image 
from the visibility measurements, simulating the Point Spread Function (PSF) blurring effect.
"""
elements.append(Paragraph(step4_text, body_style))
elements.append(Spacer(1, 0.15*inch))

# Step 5
elements.append(Paragraph("Step 5: Package for AI Training", ParagraphStyle('step', parent=heading_style, fontSize=12)))
step5_text = """
<b>What happens:</b> We save training pairs: blurry images (inputs) and perfect images (targets).
<br/><br/>
<b>Real-world analogy:</b> Like training a student on pairs of "wrong answer" and "correct answer."
<br/><br/>
<b>Technical detail:</b> We extract amplitude and phase from complex data, convert to float32, 
normalize to [0,1], and organize into train/validation/test splits with JSON metadata.
"""
elements.append(Paragraph(step5_text, body_style))
elements.append(Spacer(1, 0.2*inch))

# Usage Section
elements.append(PageBreak())
elements.append(Paragraph("How Do You Use This Project?", heading_style))

usage_intro = """
The project provides command-line tools to generate datasets and validate results.
"""
elements.append(Paragraph(usage_intro, body_style))
elements.append(Spacer(1, 0.1*inch))

elements.append(Paragraph("Command 1: Generate a Dataset", ParagraphStyle('step', parent=heading_style, fontSize=12)))
cmd1_text = """Generate 1,000 training samples with a specific random seed for reproducibility:"""
elements.append(Paragraph(cmd1_text, body_style))
elements.append(Spacer(1, 0.05*inch))
elements.append(Preformatted(
    "python generate_vla_dataset.py --output-dir ./data --n-samples 1000 --seed 42",
    code_style
))
elements.append(Spacer(1, 0.1*inch))

elements.append(Paragraph("Command 2: Quick Test with Debug Plots", ParagraphStyle('step', parent=heading_style, fontSize=12)))
cmd2_text = """Generate just 10 samples with visualization plots (great for testing):"""
elements.append(Paragraph(cmd2_text, body_style))
elements.append(Spacer(1, 0.05*inch))
elements.append(Preformatted(
    "python generate_vla_dataset.py --output-dir ./debug_test --n-samples 10 --debug",
    code_style
))
elements.append(Spacer(1, 0.1*inch))

elements.append(Paragraph("Command 3: Validate the Generated Data", ParagraphStyle('step', parent=heading_style, fontSize=12)))
cmd3_text = """Check the dataset format, statistics, and visualize samples:"""
elements.append(Paragraph(cmd3_text, body_style))
elements.append(Spacer(1, 0.05*inch))
elements.append(Preformatted(
    "python validate_dataset.py --dataset-dir ./data",
    code_style
))
elements.append(Spacer(1, 0.15*inch))

# Connection to RadioNets
elements.append(Paragraph("Connection to the RadioNets Model", heading_style))
radionets_text = """
<b>RadioNets</b> is an AI model trained to take blurry radio telescope images and "clean them up" 
to produce sharp, artifact-free images. It's like a smart deblurring algorithm for radio astronomy.
<br/><br/>
Our project provides the training data for RadioNets:
<br/>• <b>Inputs:</b> Blurry dirty images (what the telescope measures)
<br/>• <b>Targets:</b> Clean images (what we want the model to reconstruct)
<br/><br/>
RadioNets learns the mapping from blurry → clean, then can be applied to real VLA observations 
to improve data quality automatically.
"""
elements.append(Paragraph(radionets_text, body_style))
elements.append(Spacer(1, 0.2*inch))

# Real-World Example
elements.append(PageBreak())
elements.append(Paragraph("Real-World Example Walkthrough", heading_style))

example_text = """
<b>Scenario:</b> We want to generate training data for finding black hole jets.
<br/><br/>
<b>Step-by-step:</b>
<br/>1. <b>Create perfect jet image</b> → Our code draws a perfect jet source on a blank sky
<br/>2. <b>VLA observes it</b> → FFT converts it to visibility measurements
<br/>3. <b>Add system noise</b> → We add realistic telescope noise
<br/>4. <b>Create blurry version</b> → Inverse FFT makes it look like the VLA truly observed it
<br/>5. <b>Save pair</b> → (blurry_jet.npy, perfect_jet.npy) goes to training data
<br/><br/>
RadioNets trains on 10,000 of these pairs and learns: "When I see a blurry jet-like pattern, 
the real jet probably looks like this." Then scientists use RadioNets to process real VLA 
observations of actual black holes.
"""
elements.append(Paragraph(example_text, body_style))
elements.append(Spacer(1, 0.2*inch))

# Why This Approach Works
elements.append(Paragraph("Why Does This Approach Work?", heading_style))

why_text = """
<b>1. Physics-based simulation:</b> Our simulation uses actual radio astronomy physics, so the 
synthetic data behaves like real observations.
<br/><br/>
<b>2. Unlimited diversity:</b> We can generate any type of source (jets, galaxies, binary systems, etc.) 
in any configuration, providing variety that real observations can't match.
<br/><br/>
<b>3. Known ground truth:</b> We know the perfect image, so we can compute how well RadioNets 
performs without needing experts to manually verify.
<br/><br/>
<b>4. Reproducibility:</b> Synthetic data is completely reproducible—same seed gives same data every time.
<br/><br/>
<b>5. Cost-effective:</b> Generating 100,000 synthetic observations costs zero telescope time, 
whereas real VLA time is expensive and limited.
"""
elements.append(Paragraph(why_text, body_style))
elements.append(Spacer(1, 0.2*inch))

# Key Features
elements.append(Paragraph("Key Features of This Project", heading_style))

features = """
<b>✓ Modular Design</b> – Each step (sky models, visibility simulation, imaging) is independent
<br/><br/>
<b>✓ Configurable</b> – Choose antenna configurations (VLA A/B/C/D), source types, noise levels
<br/><br/>
<b>✓ Reproducible</b> – Seed control ensures exact same data if you use the same parameters
<br/><br/>
<b>✓ Fast</b> – Uses NumPy and FFT for efficient computation
<br/><br/>
<b>✓ PyTorch-compatible</b> – Data loads directly into PyTorch for training
<br/><br/>
<b>✓ Well-validated</b> – Format verified against RadioNets input specifications
<br/><br/>
<b>✓ Observable</b> – Debug mode shows plots of each step in the pipeline
"""
elements.append(Paragraph(features, body_style))
elements.append(Spacer(1, 0.2*inch))

# Summary
elements.append(PageBreak())
elements.append(Paragraph("Summary", heading_style))

summary_text = """
The RadioNets-VLA project is a <b>data generation system</b> that simulates radio telescope observations 
to create unlimited training data for AI models. By combining physics-based simulation with practical 
machine learning needs, it enables researchers to:
<br/><br/>
• Train better AI models for radio astronomy
<br/>• Avoid expensive telescope time for data collection
<br/>• Ensure reproducibility and validation
<br/>• Accelerate scientific discovery through faster image processing
<br/><br/>
The pipeline is elegant: perfect sky image → physical measurement → noisy observation → blurry image. 
This mirrors the actual journey of light from the cosmos through a radio telescope to a scientist's 
computer.
"""
elements.append(Paragraph(summary_text, body_style))
elements.append(Spacer(1, 0.3*inch))

# Footer
footer_text = f"""
<i>Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')}</i>
<br/>
<i>For technical details and implementation, see the project documentation.</i>
"""
elements.append(Paragraph(footer_text, ParagraphStyle('footer', parent=styles['Normal'], 
                                                      fontSize=9, alignment=TA_CENTER,
                                                      textColor=colors.HexColor('#999999'))))

# Build PDF
doc.build(elements)
print(f"✓ PDF created successfully: {pdf_path}")
print(f"  Location: {pdf_path}")
print(f"  File size: {__import__('os').path.getsize(pdf_path) / 1024:.1f} KB")
