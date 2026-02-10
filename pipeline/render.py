import ezdxf
import matplotlib.pyplot as plt
from ezdxf.addons.drawing import RenderContext, Frontend
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
import os

def dxf_to_image(doc: ezdxf.document.Drawing, output_path: str, dpi: int = 300) -> str:
    """
    Renders the DXF document to a high-resolution image (PNG).
    
    Args:
        doc: The DXF document to render.
        output_path: Path to save the rendered image.
        dpi: Dots per inch for the output image.
        
    Returns:
        str: The path to the saved image.
        
    Raises:
        IOError: If rendering fails.
    """
    try:
        msp = doc.modelspace()
        
        # 1. Create a render context
        ctx = RenderContext(doc)
        
        # 2. Create a backend (matplotlib)
        fig = plt.figure()
        ax = fig.add_axes([0, 0, 1, 1])

        out = MatplotlibBackend(ax)
        
        # 3. Create the frontend and draw
        Frontend(ctx, out).draw_layout(msp, finalize=True)
        
        # 4. Save the image
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=dpi)
        plt.close(fig)
        
        return output_path
        
    except Exception as e:
        raise IOError(f"Failed to render DXF to image: {e}")
