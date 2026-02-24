
import ezdxf

def create_dxf(filename="dummy.dxf"):
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Add some lines
    msp.add_line((0, 0), (10, 0), dxfattribs={'layer': '1-1PID主要物料管道'})
    msp.add_line((10, 0), (10, 10), dxfattribs={'layer': '1-1PID主要物料管道'})
    msp.add_line((10, 10), (0, 10), dxfattribs={'layer': '1-1PID主要物料管道'})
    msp.add_line((0, 10), (0, 0), dxfattribs={'layer': '1-1PID主要物料管道'})

    # Add a circle (representing a valve or instrument)
    msp.add_circle((5, 0), radius=1, dxfattribs={'layer': '0'})

    # Add some text
    msp.add_text("TEST-TAG-001", dxfattribs={'insert': (5, 5), 'layer': 'TEXT'})

    doc.saveas(filename)
    print(f"Created {filename}")

if __name__ == "__main__":
    create_dxf()
